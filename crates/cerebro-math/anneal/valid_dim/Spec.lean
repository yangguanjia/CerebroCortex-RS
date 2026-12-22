module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

/-- Universal body-last contract for `vec_ops::valid_embedding_dim`:
    For ALL $2^{32}$ unsigned 32-bit values `d` (`truncateBits .i32 d = d`),
    `valid_embedding_dim(d)` terminates cleanly and returns `d == 384`. -/
noncomputable def validDimContract (program : Program) : Prop :=
  ∀ (d : BitVec 128), truncateBits .i32 d = d →
    Behavior (entryProgForBody program 0)
      { args := [.scalar ⟨.i32, false, d⟩] }
      (.returned ⟨.bool (d == BitVec.ofNat 128 384), ⟨[]⟩⟩)

noncomputable def specs : Specs := ⟨fun _ _ => True, validDimContract⟩

end Spec

end
