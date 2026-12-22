module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- Mathematical clamping model for FSRS stability in basis points `[10, 36500]`:
    - `x < 10` → `10`
    - `x > 36500` → `36500`
    - `10 ≤ x ≤ 36500` → `x` -/
def expectedClamp (x : BitVec 128) : BitVec 128 :=
  if x.toNat < 10 then BitVec.ofNat 128 10
  else if x.toNat > 36500 then BitVec.ofNat 128 36500
  else x

/-- Universal body-last contract for `fsrs::clamp_stability_bp`:
    For ALL $2^{32}$ unsigned 32-bit values `x` (`truncateBits .i32 x = x`):
    1. `expectedClamp x` lies strictly in `[10, 36500]`.
    2. `clamp_stability_bp(x)` terminates cleanly and returns `expectedClamp x`. -/
noncomputable def clampStabilityContract (program : Program) : Prop :=
  ∀ (x : BitVec 128), truncateBits .i32 x = x →
    10 ≤ (expectedClamp x).toNat ∧ (expectedClamp x).toNat ≤ 36500 ∧
    Behavior (entryProgForBody program 0)
      { args := [.scalar ⟨.i32, false, x⟩] }
      (.returned ⟨.scalar ⟨.i32, false, expectedClamp x⟩, ⟨[]⟩⟩)

noncomputable def specs : Specs := ⟨fun _ _ => True, clampStabilityContract⟩

end Spec

end
