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
    /// Mark `victims` as leaving for `claim`. `None` if one has no supervisor
    /// any more: a config reload removed it, and is already stopping it.
    ///
    /// Call it under the hold of the table lock that pledges the memory, so
    /// nobody sees the claim beside victims that look set to stay.
    pub fn announce<'a>(
        registry: &SupervisorRegistry,
        claim: &SmolStr,
        victims: impl IntoIterator<Item = &'a SmolStr>,
    ) -> Option<Self> {
        let victims = victims
            .into_iter()
            .map(|victim| {
                let handle = registry.get(victim)?;
                let notice = handle.announce_eviction(claim);
                Some((handle, notice))
            })
            .collect::<Option<_>>()?;
        Some(Self { victims })
    }

    /// Follow the claim to a new key in the table, under the same hold of its
    /// lock.
    pub fn rename(&mut self, claim: &SmolStr) {
        for (victim, notice) in &mut self.victims {
            *notice = victim.announce_eviction(claim);
        }
    }

    /// Pledge `want` to `name`, out of the victims' pledges as far as they go,
    /// and note with each victim how much of its use the claim now covers.
    ///
    /// This is for a start, which gives its claim up only once its victims are
    /// gone. A claim that can go sooner needs [`Self::take_over_returnably`].
    pub(crate) fn take_over(
        &self,
        table: &mut AllocationTable,
        name: &SmolStr,
        want: &BTreeMap<DeviceSlot, u64>,
    ) {
        self.hand_over_from(|_| true, table, name, want);
    }

    /// [`Self::take_over`] for a claim that may be given up while its victims
    /// are still stopping, with what it takes to return their pledges.
    ///
    /// A victim without a run keeps its pledge, because there is no run to
    /// return it to. The pledge can be in use all the same: a start that is
    /// making room has taken it over from a victim of its own.
    pub fn take_over_returnably(
        &self,
        table: &mut AllocationTable,
        name: &SmolStr,
        want: &BTreeMap<DeviceSlot, u64>,
    ) -> Takeover {
        let has_run = |victim: &SupervisorHandle| victim.peek().run_id.is_some();
        self.hand_over_from(has_run, table, name, want)
    }

    fn hand_over_from(
        &self,
        gives: impl Fn(&SupervisorHandle) -> bool,
        table: &mut AllocationTable,
        name: &SmolStr,
        want: &BTreeMap<DeviceSlot, u64>,
    ) -> Takeover {
        let givers = self.victims.iter().filter(|(victim, _)| gives(victim));
        let names: Vec<_> = givers.map(|(victim, _)| victim.name.clone()).collect();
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

    /// Announce the victims' pledges, which taking them over changed.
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
    /// over before its pledge is released, which takes the lock held here.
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A victim that is still launching has no run. A start takes its pledge
    /// even so, or the table would ask for both of them until it is gone. A
    /// reservation could not return the pledge, and leaves it.
    #[test]
    fn only_a_start_takes_the_pledge_of_a_victim_without_a_run() {
        let gpu = DeviceSlot::Gpu(0);
        let want = BTreeMap::from([(gpu.clone(), 14)]);
        // The victim's run, who claims the memory, and what the victim keeps.
        for (run, returnable, left) in [
            (None, false, 0),
            (None, true, 14),
            (Some(1), false, 0),
            (Some(1), true, 0),
        ] {
            let (mut victim, _mailbox) = SupervisorHandle::stub_with_mailbox();
            victim.name = "victim".into();
            if let Some(run) = run {
                victim.set_run_for_test(run);
            }
            let registry = SupervisorRegistry::new();
            registry.insert("victim".into(), Arc::new(victim));
            let mut table = AllocationTable::from([("victim".into(), want.clone())]);

            let eviction =
                Eviction::announce(&registry, &"claim".into(), [&"victim".into()]).unwrap();
            let claim = "claim".into();
            if returnable {
                eviction
                    .take_over_returnably(&mut table, &claim, &want)
                    .give_back(&mut table);
                assert_eq!(table["victim"][&gpu], 14, "returned to run {run:?}");
                eviction.take_over_returnably(&mut table, &claim, &want);
            } else {
                eviction.take_over(&mut table, &claim, &want);
            }
            let case = format!("run: {run:?}, returnable: {returnable}");
            assert_eq!(table["victim"][&gpu], left, "{case}");
            assert_eq!(table["claim"][&gpu], 14, "{case}");
        }
    }
}
