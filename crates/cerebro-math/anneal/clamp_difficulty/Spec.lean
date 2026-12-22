module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- Mathematical clamping model for FSRS difficulty integer `[1, 10]`:
    - `d < 1` → `1`
    - `d > 10` → `10`
    - `1 ≤ d ≤ 10` → `d` -/
def expectedDifficultyClamp (d : BitVec 128) : BitVec 128 :=
  if d.toNat < 1 then BitVec.ofNat 128 1
  else if d.toNat > 10 then BitVec.ofNat 128 10
  else d

/-- Universal body-last contract for `fsrs::clamp_difficulty_int`:
    For ALL $2^{32}$ unsigned 32-bit values `d` (`truncateBits .i32 d = d`):
    1. `expectedDifficultyClamp d` lies strictly in `[1, 10]`.
    2. `clamp_difficulty_int(d)` terminates cleanly and returns `expectedDifficultyClamp d`. -/
noncomputable def clampDifficultyContract (program : Program) : Prop :=
  ∀ (d : BitVec 128), truncateBits .i32 d = d →
    1 ≤ (expectedDifficultyClamp d).toNat ∧ (expectedDifficultyClamp d).toNat ≤ 10 ∧
    Behavior (entryProgForBody program 0)
      { args := [.scalar ⟨.i32, false, d⟩] }
      (.returned ⟨.scalar ⟨.i32, false, expectedDifficultyClamp d⟩, ⟨[]⟩⟩)

/-- Non-vacuity witness: `5` satisfies `truncateBits .i32 d = d`. -/
theorem non_vacuity_witness : truncateBits .i32 (BitVec.ofNat 128 5) = BitVec.ofNat 128 5 := by
  decide

noncomputable def specs : Specs := ⟨fun _ _ => True, clampDifficultyContract⟩

end Spec

end
