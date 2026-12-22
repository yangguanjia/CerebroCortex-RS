module
prelude
public import Expected
import Anneal.MirWp
import Anneal.AiPcc

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.AiPcc Anneal.AiPcc.AutoProve

private def entryTail : List LocalSlot := []
private theorem entryTail_eq : entryLocalsTail Captured.body_0 = entryTail := rfl

private theorem scalarWf_i8 (x : BitVec 128) (hTrunc : truncateBits .i8 x = x) :
    ScalarVal.wf ⟨.i8, false, x⟩ = true := by
  unfold ScalarVal.wf
  dsimp only
  rw [hTrunc]
  exact beq_self_eq_true x

private theorem checkVal_i8 (x : BitVec 128) (hTrunc : truncateBits .i8 x = x) :
    checkVal (.scalar ⟨.i8, false, x⟩) (.int .i8 false) = true := by
  have hWf := scalarWf_i8 x hTrunc
  dsimp only [checkVal, Val.ty?]
  rw [ite_bool_true hWf]
  rfl

private theorem valid_args (scope : BitVec 128) (owner : Bool)
    (hTrunc : truncateBits .i8 scope = scope) :
    ValidEntryArgs Captured.body_0 [.scalar ⟨.i8, false, scope⟩, .bool owner] := by
  unfold ValidEntryArgs checkArgsMatch
  dsimp only [Captured.body_0, List.drop, List.take]
  rw [checkVal_i8 scope hTrunc]
  rfl

private theorem switch_cons_hit (x k : BitVec 128) (t oth : BasicBlockId)
    (rest : List (BitVec 128 × BasicBlockId))
    (hTrunc : truncateBits .i8 x = x)
    (hTk : truncateBits .i8 k = k)
    (hEq : (x == k) = true) :
    evalSwitchBranches .i8 x oth ((k, t) :: rest) = .ok t := by
  have hNe : (truncateBits .i8 k != k) = false := by
    rw [hTk]; dsimp only [bne]; rw [beq_self_eq_true]; rfl
  change (if (truncateBits .i8 k != k) = true then .error .unsupported
    else if (truncateBits .i8 x == truncateBits .i8 k) = true then .ok t
    else evalSwitchBranches .i8 x oth rest) = .ok t
  rw [ite_bool_false hNe, hTrunc, hTk, ite_bool_true hEq]

private theorem switch_cons_miss (x k : BitVec 128) (t oth : BasicBlockId)
    (rest : List (BitVec 128 × BasicBlockId))
    (hTrunc : truncateBits .i8 x = x)
    (hTk : truncateBits .i8 k = k)
    (hNeq : (x == k) = false) :
    evalSwitchBranches .i8 x oth ((k, t) :: rest) =
      evalSwitchBranches .i8 x oth rest := by
  have hNe : (truncateBits .i8 k != k) = false := by
    rw [hTk]; dsimp only [bne]; rw [beq_self_eq_true]; rfl
  change (if (truncateBits .i8 k != k) = true then .error .unsupported
    else if (truncateBits .i8 x == truncateBits .i8 k) = true then .ok t
    else evalSwitchBranches .i8 x oth rest) = evalSwitchBranches .i8 x oth rest
  rw [ite_bool_false hNe, hTrunc, hTk, ite_bool_false hNeq]

private theorem executes_can_write (scope : BitVec 128) (owner : Bool)
    (hTrunc : truncateBits .i8 scope = scope) :
    Executes Captured.body_0
      (mkState 0 0 (entryLocals Captured.body_0 [.scalar ⟨.i8, false, scope⟩, .bool owner] entryTail))
      (.bool (Spec.expectedWrite scope owner)) := by
  dsimp only [entryLocals, entryTail, Captured.body_0, List.map, List.append, liveUninitSlot]
  apply Executes.next rfl
  cases h0 : (scope == BitVec.ofNat 128 0) with
  | true =>
    unfold Spec.expectedWrite
    rw [ite_bool_true h0]
    have hSw : evalSwitchBranches .i8 scope 1
        [(BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] = .ok 3 :=
      switch_cons_hit scope (BitVec.ofNat 128 0) 3 1 _ hTrunc rfl h0
    apply Executes.next
    · change (match evalSwitchBranches .i8 scope 1
          [(BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] with
        | .error k => StepResult.fault k
        | .ok bb => StepResult.step (mkState bb 0 [.immediate none,
            .immediate (some (.scalar ⟨.i8, false, scope⟩)), .immediate (some (.bool owner))])) = _
      rw [hSw]
    apply Executes.next rfl
    apply Executes.next rfl
    exact Executes.ret rfl
  | false =>
    cases h1 : (scope == BitVec.ofNat 128 1) with
    | true =>
      unfold Spec.expectedWrite
      rw [ite_bool_false h0, ite_bool_true h1]
      have hSw : evalSwitchBranches .i8 scope 1
          [(BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] = .ok 2 := by
        rw [switch_cons_miss scope (BitVec.ofNat 128 0) 3 1 _ hTrunc rfl h0]
        exact switch_cons_hit scope (BitVec.ofNat 128 1) 2 1 _ hTrunc rfl h1
      apply Executes.next
      · change (match evalSwitchBranches .i8 scope 1
            [(BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] with
          | .error k => StepResult.fault k
          | .ok bb => StepResult.step (mkState bb 0 [.immediate none,
              .immediate (some (.scalar ⟨.i8, false, scope⟩)), .immediate (some (.bool owner))])) = _
        rw [hSw]
      apply Executes.next rfl
      apply Executes.next rfl
      exact Executes.ret rfl
    | false =>
      unfold Spec.expectedWrite
      rw [ite_bool_false h0, ite_bool_false h1]
      have hSw : evalSwitchBranches .i8 scope 1
          [(BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] = .ok 1 := by
        rw [switch_cons_miss scope (BitVec.ofNat 128 0) 3 1 _ hTrunc rfl h0]
        rw [switch_cons_miss scope (BitVec.ofNat 128 1) 2 1 _ hTrunc rfl h1]
        rfl
      apply Executes.next
      · change (match evalSwitchBranches .i8 scope 1
            [(BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] with
          | .error k => StepResult.fault k
          | .ok bb => StepResult.step (mkState bb 0 [.immediate none,
              .immediate (some (.scalar ⟨.i8, false, scope⟩)), .immediate (some (.bool owner))])) = _
        rw [hSw]
      apply Executes.next rfl
      apply Executes.next rfl
      exact Executes.ret rfl

theorem totalCorrectness : Spec.canWriteContract Captured.program := by
  intro scope owner hTrunc
  have hValid := valid_args scope owner hTrunc
  have hLoc := initLocalsLoop_eq_entryLocals hValid (by decide) entryTail_eq
  have hRet := returns_of_entryLocals hLoc (executes_returns (executes_can_write scope owner hTrunc))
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
