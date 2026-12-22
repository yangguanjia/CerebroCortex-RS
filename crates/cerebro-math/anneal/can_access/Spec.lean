module
prelude
public import Trusted.MirSemantics

@[expose] public section

namespace Spec

open Trusted.MirAst Trusted.MirSemantics

def outBool (b : Bool) : TerminalOut :=
  .returned ⟨.bool b, ⟨[]⟩⟩

/-- Body-last security specification for `visibility::can_access_truth_table`
    across ALL 256 `u8` scopes × 256 `u8` visibilities × 16 boolean flags = 1,048,576 inputs:
    - `scope = 2` (SharedOnly): sees ONLY `vis = 0` (Shared)
    - `scope = 0` (Global): sees Shared (`0`), Thread (`2`), and Private (`1`) iff `incPriv || on_`
    - `scope = 1` (ForAgent): sees Shared (`0`), Private (`1`) iff `om`, Thread (`2`) iff `om || tm`
    - ALL unknown scope tags (`3..255`) and unknown visibility tags (`3..255`) fail closed (`false`). -/
def expectedAccess (scope : BitVec 128) (incPriv : Bool) (vis : BitVec 128)
    (om on_ tm : Bool) : Bool :=
  if scope == BitVec.ofNat 128 2 then
    vis == BitVec.ofNat 128 0
  else if scope == BitVec.ofNat 128 0 then
    if vis == BitVec.ofNat 128 0 || vis == BitVec.ofNat 128 2 then true
    else if vis == BitVec.ofNat 128 1 then incPriv || on_
    else false
  else if scope == BitVec.ofNat 128 1 then
    if vis == BitVec.ofNat 128 0 then true
    else if vis == BitVec.ofNat 128 1 then om
    else if vis == BitVec.ofNat 128 2 then om || tm
    else false
  else
    false

/-- Universal total correctness across all $256 \times 256 \times 16 = 1{,}048{,}576$ inputs. -/
noncomputable def canAccessContract (program : Program) : Prop :=
  ∀ (scope vis : BitVec 128) (incPriv om on_ tm : Bool),
    truncateBits .i8 scope = scope →
    truncateBits .i8 vis = vis →
    Behavior (entryProgForBody program 0)
      { args := [.scalar ⟨.i8, false, scope⟩, .bool incPriv, .scalar ⟨.i8, false, vis⟩,
                 .bool om, .bool on_, .bool tm] }
      (outBool (expectedAccess scope incPriv vis om on_ tm))

noncomputable def specs : Specs := ⟨fun _ _ => True, canAccessContract⟩

end Spec

end
