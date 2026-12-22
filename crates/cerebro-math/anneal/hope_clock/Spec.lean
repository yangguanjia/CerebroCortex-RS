module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- Mathematical 4-quadrant partition model for HOPE Novelty × PE gating:
    - `nov ≥ novT ∧ pe ≥ peT` → `0` (`QUAD_TOPIC_SHIFT`)
    - `nov ≥ novT ∧ pe < peT` → `1` (`QUAD_NOVEL_CONSISTENT`)
    - `nov < novT ∧ pe ≥ peT` → `2` (`QUAD_FAMILIAR_SURPRISE`)
    - `nov < novT ∧ pe < peT` → `3` (`QUAD_REDUNDANT`) -/
def expectedQuadrant (nov pe novT peT : BitVec 128) : BitVec 128 :=
  if nov.toNat ≥ novT.toNat then
    if pe.toNat ≥ peT.toNat then BitVec.ofNat 128 0
    else BitVec.ofNat 128 1
  else
    if pe.toNat ≥ peT.toNat then BitVec.ofNat 128 2
    else BitVec.ofNat 128 3

/-- Universal body-last contract for `hope_clock::classify_quadrant_bp`:
    For ALL $2^{128}$ combinations of `(nov, pe, novT, peT) : u32 × u32 × u32 × u32`:
    1. `expectedQuadrant` lies strictly in `0..=3` (exhaustive, mutually exclusive).
    2. `classify_quadrant_bp(nov, pe, novT, peT)` terminates cleanly without panicking
       and returns the exact `u8` quadrant value `expectedQuadrant nov pe novT peT`. -/
noncomputable def classifyQuadrantContract (program : Program) : Prop :=
  ∀ (nov pe novT peT : BitVec 128),
    truncateBits .i32 nov = nov →
    truncateBits .i32 pe = pe →
    truncateBits .i32 novT = novT →
    truncateBits .i32 peT = peT →
    (expectedQuadrant nov pe novT peT).toNat ≤ 3 ∧
    Behavior (entryProgForBody program 0)
      { args := [
          .scalar ⟨.i32, false, nov⟩,
          .scalar ⟨.i32, false, pe⟩,
          .scalar ⟨.i32, false, novT⟩,
          .scalar ⟨.i32, false, peT⟩
        ] }
      (.returned ⟨.scalar ⟨.i8, false, expectedQuadrant nov pe novT peT⟩, ⟨[]⟩⟩)

noncomputable def specs : Specs := ⟨fun _ _ => True, classifyQuadrantContract⟩

end Spec

end
