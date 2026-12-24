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

    /// Pledge `want` to `name`, out of the victims' pledges as far as they go,
    /// and note with each victim how much of its use the claim now covers.
    pub fn take_over(
        &self,
        table: &mut AllocationTable,
        name: &SmolStr,
        want: &BTreeMap<DeviceSlot, u64>,
    ) -> Takeover {
        let names: Vec<_> = self.victims.iter().map(|(v, _)| v.name.clone()).collect();
        let before = table.clone();
        let mut covered = hand_over(table, &names, name, want);
        let shares = self.victims.iter().filter_map(|(victim, _)| {
            let covered = covered.remove(&victim.name)?;
            let run_id = victim.note_handed_over(&covered)?;
            let mut taken = before.get(&victim.name)?.clone();
            let left = table.get(&victim.name)?;
            for (slot, mb) in &mut taken {
                *mb -= left.get(slot).copied().unwrap_or(0);
            }
            Some(Share {
                victim: victim.clone(),
                run_id,
                taken,
                covered,
            })
        });
        Takeover(shares.collect())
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
pub struct Takeover(Vec<Share>);

/// One victim's part of a [`Takeover`].
#[derive(Clone)]
struct Share {
    victim: Arc<SupervisorHandle>,
    run_id: i64,
    /// What left the victim's pledge for the claim's.
    taken: BTreeMap<DeviceSlot, u64>,
    /// How much of the victim's use the claim covers. That is more than was
    /// taken if the claim had room to spare for the victim to grow into.
    covered: BTreeMap<DeviceSlot, u64>,
}

impl Takeover {
    /// Return what was taken from every victim that has not stopped, in the
    /// same hold of the lock that removes the claim's own pledge. None of the
    /// victim's use is covered by the claim any more, so all of that is
    /// withdrawn, not only what was taken: a pledge that follows the victim's
    /// use would otherwise stay short by the rest.
    ///
    /// A victim may have stopped and started again since, with a new pledge
    /// that owes nothing to this claim. Its run tells the two apart: a run is
    /// over before its pledge is released, which takes the lock held here. A
    /// victim that had no run yet is not recorded, and stops once it has one.
    pub fn give_back(&self, table: &mut AllocationTable) {
        for share in &self.0 {
            if share.victim.peek().run_id != Some(share.run_id) {
                continue;
            }
            if let Some(row) = table.get_mut(&share.victim.name) {
                for (slot, mb) in &share.taken {
                    *row.entry(slot.clone()).or_default() += mb;
                }
            }
            share
                .victim
                .withdraw_handed_over(share.run_id, &share.covered);
        }
    }

    /// Announce the victims' pledges, which [`Self::give_back`] changed.
    pub fn publish_pledges(&self, deps: &SupervisorDeps) {
        for share in &self.0 {
            publish_pledge(deps, &share.victim.name);
        }
    }
}
