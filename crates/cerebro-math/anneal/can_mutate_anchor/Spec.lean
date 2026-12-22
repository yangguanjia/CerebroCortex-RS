module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def outBool (b : Bool) : TerminalOut :=
  .returned ⟨.bool b, ⟨[]⟩⟩

/-- Sovereignty invariant for autonomous evolution:
    - Autonomous actor (`isSov = false`) may NEVER mutate an `anchor:core` node (`isAnchor = true`).
    - Non-anchor nodes (`isAnchor = false`) or sovereign actors (`isSov = true`) are permitted. -/
def expectedCanMutate (isAnchor isSov : Bool) : Bool :=
  !isAnchor || isSov

/-- Universal body-last contract for `evolution::can_mutate_anchor_core`:
    For ALL `(is_anchor, is_sov) ∈ Bool × Bool`, `can_mutate_anchor_core` terminates cleanly
    and returns `!is_anchor || is_sov`. -/
noncomputable def canMutateAnchorContract (program : Program) : Prop :=
  ∀ (is_anchor is_sov : Bool),
    Behavior (entryProgForBody program 0)
      { args := [.bool is_anchor, .bool is_sov] }
      (outBool (expectedCanMutate is_anchor is_sov))

/-- Non-vacuity witness: sovereign invariant rejects autonomous mutation of `anchor:core`. -/
theorem non_vacuity_witness : expectedCanMutate true false = false := by
  decide

noncomputable def specs : Specs := ⟨fun _ _ => True, canMutateAnchorContract⟩

end Spec

end
