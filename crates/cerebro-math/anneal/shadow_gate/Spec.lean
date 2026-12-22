module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- Mathematical fail-closed Shadow Gate promotion predicate:
    Promotes iff:
    1. `l5 = 0` (zero L5 hallucination false amplifications),
    2. `sRank ≥ aRank` (effective rank does not regress),
    3. `aPe > 0` (strictly positive active prediction error baseline), and
    4. `sPe * 100 ≤ aPe * 98` (at least 2% net PE reduction, exact in `Nat`). -/
def expectedPromote (sPe aPe sRank aRank l5 : BitVec 128) : Bool :=
  decide (l5.toNat = 0 ∧ sRank.toNat ≥ aRank.toNat ∧ aPe.toNat > 0 ∧ sPe.toNat * 100 ≤ aPe.toNat * 98)

/-- Universal body-last contract for `shadow_gate::should_promote_shadow_bp`:
    For ALL $2^{160}$ combinations of `(sPe, aPe, sRank, aRank, l5) : u32^5`:
    `should_promote_shadow_bp` terminates cleanly without panicking or overflowing
    and returns `expectedPromote sPe aPe sRank aRank l5`. -/
noncomputable def shadowGateContract (program : Program) : Prop :=
  ∀ (sPe aPe sRank aRank l5 : BitVec 128),
    truncateBits .i32 sPe = sPe →
    truncateBits .i32 aPe = aPe →
    truncateBits .i32 sRank = sRank →
    truncateBits .i32 aRank = aRank →
    truncateBits .i32 l5 = l5 →
    Behavior (entryProgForBody program 0)
      { args := [
          .scalar ⟨.i32, false, sPe⟩,
          .scalar ⟨.i32, false, aPe⟩,
          .scalar ⟨.i32, false, sRank⟩,
          .scalar ⟨.i32, false, aRank⟩,
          .scalar ⟨.i32, false, l5⟩
        ] }
      (.returned ⟨.bool (expectedPromote sPe aPe sRank aRank l5), ⟨[]⟩⟩)

noncomputable def specs : Specs := ⟨fun _ _ => True, shadowGateContract⟩

end Spec

end
