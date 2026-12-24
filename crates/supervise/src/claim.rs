//! What a start and a manual reservation share when they evict: marking the
//! services that have to stop, taking over their pledges, and stopping them.
//!
//! Both pledge their memory before any of it is released, so that nothing
//! else can be placed in what a victim leaves. The pledge is taken from the
//! victims as far as they hold it, and the table then asks for the larger of
//! the two rather than for both; see [`hand_over`]. Each caller keeps its own
//! rules for whom it may evict and for what follows the drains.

use std::{collections::BTreeMap, sync::Arc};

use ananke_allocator::{AllocationTable, eviction::hand_over};
use ananke_config::DeviceSlot;
use futures::future::join_all;
use smol_str::SmolStr;

use crate::{
    SupervisorDeps,
    context::publish_pledge,
    drain::DrainReason,
    handle::{DrainNotice, SupervisorHandle},
    registry::SupervisorRegistry,
};

/// Services that have to stop for a claim, each marked as leaving until it
/// has stopped or this is dropped.
#[derive(Default)]
pub struct Eviction {
    victims: Vec<(Arc<SupervisorHandle>, DrainNotice)>,
}

impl Eviction {
    /// Mark `victims` as leaving. `None` if one has no supervisor any more: a
    /// config reload removed it, and is already stopping it.
    ///
    /// Call it under the hold of the table lock that pledges the memory, so
    /// nobody sees the claim beside victims that look set to stay.
    pub fn announce<'a>(
        registry: &SupervisorRegistry,
        victims: impl IntoIterator<Item = &'a SmolStr>,
    ) -> Option<Self> {
        let victims = victims
            .into_iter()
            .map(|victim| {
                let handle = registry.get(victim)?;
                let notice = handle.announce_drain();
                Some((handle, notice))
            })
            .collect::<Option<_>>()?;
        Some(Self { victims })
    }

    /// Pledge `want` to `name`, out of the victims' pledges as far as they go.
    pub fn take_over(
        &self,
        table: &mut AllocationTable,
        name: &SmolStr,
        want: &BTreeMap<DeviceSlot, u64>,
    ) -> Takeover {
        let names: Vec<_> = self.victims.iter().map(|(v, _)| v.name.clone()).collect();
        let before: Vec<_> = names.iter().map(|name| table.get(name).cloned()).collect();
        hand_over(table, &names, name, want);
        let taken = self
            .victims
            .iter()
            .zip(before)
            .filter_map(|((v, _), before)| {
                let mut taken = before?;
                let left = table.get(&v.name)?;
                for (slot, mb) in &mut taken {
                    *mb -= left.get(slot).copied().unwrap_or(0);
                }
                Some((v.clone(), v.peek().run_id?, taken))
            });
        Takeover(taken.collect())
    }

    /// Announce the victims' pledges, which [`Self::take_over`] changed.
    pub fn publish_pledges(&self, deps: &SupervisorDeps) {
        for (victim, _) in &self.victims {
            publish_pledge(deps, &victim.name);
        }
    }

    /// Stop every victim, all at once, and return when the last has released
    /// its memory. A busy one finishes its requests first.
    pub async fn drain(self) {
        join_all(self.victims.into_iter().map(|(victim, notice)| async move {
            victim.begin_drain(DrainReason::Eviction).await;
            drop(notice);
        }))
        .await;
    }
}

/// What a claim took from its victims, so that it can be returned if the claim
/// is given up while they are still stopping. A drain cannot be called back,
/// but until it ends the victim holds its memory and needs its pledge.
#[derive(Clone, Default)]
pub struct Takeover(Vec<(Arc<SupervisorHandle>, i64, BTreeMap<DeviceSlot, u64>)>);

impl Takeover {
    /// Return what was taken from every victim that has not stopped, in the
    /// same hold of the lock that removes the claim's own pledge.
    ///
    /// A victim may have stopped and started again since, with a new pledge
    /// that owes nothing to this claim. Its run tells the two apart: a run is
    /// over before its pledge is released, which takes the lock held here. A
    /// victim that had no run yet is not recorded, and stops once it has one.
    pub fn give_back(&self, table: &mut AllocationTable) {
        for (victim, run_id, taken) in &self.0 {
            if victim.peek().run_id != Some(*run_id) {
                continue;
            }
            if let Some(row) = table.get_mut(&victim.name) {
                for (slot, mb) in taken {
                    *row.entry(slot.clone()).or_default() += mb;
                }
            }
        }
    }

    /// Announce the victims' pledges, which [`Self::give_back`] changed.
    pub fn publish_pledges(&self, deps: &SupervisorDeps) {
        for (victim, ..) in &self.0 {
            publish_pledge(deps, &victim.name);
        }
    }
}
