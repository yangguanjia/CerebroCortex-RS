module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def outBool (b : Bool) : TerminalOut :=
  .returned ⟨.bool b, ⟨[]⟩⟩

/-- Body-last mathematical contract for write-ownership across ALL 256 `u8` scope tags:
    - Scope 0 (Global): admin write (`true`)
    - Scope 1 (ForAgent): owner-only write (`ownerMatches`)
    - Scope 2 (SharedOnly) and ALL unknown tags `3..255`: fail closed (`false`) -/
def expectedWrite (scope : BitVec 128) (ownerMatches : Bool) : Bool :=
  if scope == BitVec.ofNat 128 0 then true
  else if scope == BitVec.ofNat 128 1 then ownerMatches
  else false

/-- Universal total correctness across ALL 256 `u8` scope values × 2 `bool` states = 512 inputs,
    including ALL unknown tags `3..255` failing closed. -/
noncomputable def canWriteContract (program : Program) : Prop :=
  ∀ (scope : BitVec 128) (owner : Bool), truncateBits .i8 scope = scope →
    Behavior (entryProgForBody program 0)
      { args := [.scalar ⟨.i8, false, scope⟩, .bool owner] }
      (outBool (expectedWrite scope owner))

noncomputable def specs : Specs := ⟨fun _ _ => True, canWriteContract⟩

end Spec

end
