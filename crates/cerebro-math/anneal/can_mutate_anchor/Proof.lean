module
prelude
public import Expected
import Anneal.MirWp
import Anneal.AiPcc

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.AiPcc Anneal.AiPcc.AutoProve

private theorem valid_args (is_anchor is_sov : Bool) :
    ValidEntryArgs Captured.body_0 [.bool is_anchor, .bool is_sov] := by
  unfold ValidEntryArgs checkArgsMatch
  cases is_anchor <;> cases is_sov <;> rfl

private theorem executes_can_mutate (is_anchor is_sov : Bool) :
    Executes Captured.body_0
      (mkState 0 0 (entryLocals Captured.body_0 [.bool is_anchor, .bool is_sov] (entryLocalsTail Captured.body_0)))
      (.bool (Spec.expectedCanMutate is_anchor is_sov)) := by
  cases is_anchor <;> cases is_sov <;>
    (dsimp only [entryLocals, entryLocalsTail, Captured.body_0, List.map, List.append, liveUninitSlot,
        Spec.expectedCanMutate];
     repeat (first | exact Executes.ret rfl | apply Executes.next rfl))

theorem totalCorrectness : Spec.canMutateAnchorContract Captured.program := by
  intro is_anchor is_sov
  have hValid := valid_args is_anchor is_sov
  have hLoc := initLocalsLoop_eq_entryLocals hValid (by decide) rfl
  have hRet := returns_of_entryLocals hLoc (executes_returns (executes_can_mutate is_anchor is_sov))
  exact behavior_of_returns
    (p := Captured.program) (defId := 0) (body := Captured.body_0)
    rfl rfl hValid hRet rfl

public theorem verify : Expected.claim := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, rfl, ?_, totalCorrectness⟩
  intro id body found
  cases id with
  | zero =>
      have same : Captured.program.bodies[0] = body := Option.some.inj found
      subst body
      exact bodyVerified_of_autoVerifyAcyclic found rfl rfl
  | succ id => cases found

end Proof
