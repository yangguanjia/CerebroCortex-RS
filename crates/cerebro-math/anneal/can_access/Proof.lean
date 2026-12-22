module
prelude
public import Expected
import Anneal.MirWp
import Anneal.AiPcc

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.AiPcc Anneal.AiPcc.AutoProve

private def entryTail : List LocalSlot := [.dead, .dead, .dead]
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

private theorem valid_args (scope vis : BitVec 128) (incPriv om on_ tm : Bool)
    (hScope : truncateBits .i8 scope = scope)
    (hVis : truncateBits .i8 vis = vis) :
    ValidEntryArgs Captured.body_0
      [.scalar ⟨.i8, false, scope⟩, .bool incPriv, .scalar ⟨.i8, false, vis⟩,
       .bool om, .bool on_, .bool tm] := by
  unfold ValidEntryArgs checkArgsMatch
  dsimp only [Captured.body_0, List.drop, List.take, checkArgsMatch]
  rw [checkVal_i8 scope hScope, checkVal_i8 vis hVis]
  rfl

private theorem int_ofNat_beq_bv (d : BitVec 128) (k : Nat)
    (hk : (BitVec.ofNat 128 k).toNat = k) :
    (Int.ofNat d.toNat == Int.ofNat k) = (d == BitVec.ofNat 128 k) := by
  cases h : (d == BitVec.ofNat 128 k) with
  | true =>
    have hEq : d = BitVec.ofNat 128 k := eq_of_beq h
    subst hEq
    rw [hk]
    exact beq_self_eq_true (Int.ofNat k)
  | false =>
    cases hi : (Int.ofNat d.toNat == Int.ofNat k) with
    | false => rfl
    | true =>
      have hEqI : Int.ofNat d.toNat = Int.ofNat k := eq_of_beq hi
      have hEqN : d.toNat = k := Int.ofNat.inj hEqI
      have hEqB : d = BitVec.ofNat 128 k := bitVec_eq_of_toNat_eq (hEqN.trans hk.symm)
      rw [hEqB, beq_self_eq_true] at h
      cases h

private theorem cmp_vis_eq_0 (vis : BitVec 128) (hVis : truncateBits .i8 vis = vis) :
    evalBinOp .eq (.scalar ⟨.i8, false, vis⟩) (.scalar ⟨.i8, false, BitVec.ofNat 128 0⟩) =
      .ok (.bool (vis == BitVec.ofNat 128 0)) := by
  rw [(evalBinOp_cmp_eq .i8 false vis (BitVec.ofNat 128 0)).1]
  rw [decodeScalar_unsigned, ← toNat_truncateBits, hVis]
  have h0 : decodeScalar ⟨.i8, false, BitVec.ofNat 128 0⟩ = Int.ofNat 0 := by decide
  rw [h0, int_ofNat_beq_bv vis 0 (by decide)]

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

private def baseLocals (scope vis : BitVec 128) (incPriv om on_ tm : Bool) : List LocalSlot :=
  [.immediate none, .immediate (some (.scalar ⟨.i8, false, scope⟩)),
   .immediate (some (.bool incPriv)), .immediate (some (.scalar ⟨.i8, false, vis⟩)),
   .immediate (some (.bool om)), .immediate (some (.bool on_)),
   .immediate (some (.bool tm)), .dead, .dead, .dead]

private theorem executes_can_access (scope vis : BitVec 128) (incPriv om on_ tm : Bool)
    (hScope : truncateBits .i8 scope = scope)
    (hVis : truncateBits .i8 vis = vis) :
    Executes Captured.body_0
      (mkState 0 0 (entryLocals Captured.body_0
        [.scalar ⟨.i8, false, scope⟩, .bool incPriv, .scalar ⟨.i8, false, vis⟩,
         .bool om, .bool on_, .bool tm] entryTail))
      (.bool (Spec.expectedAccess scope incPriv vis om on_ tm)) := by
  dsimp only [entryLocals, entryTail, Captured.body_0, List.map, List.append, liveUninitSlot]
  apply Executes.next rfl
  cases hs2 : (scope == BitVec.ofNat 128 2) with
  | true =>
    unfold Spec.expectedAccess
    rw [ite_bool_true hs2]
    have hSw : evalSwitchBranches .i8 scope 1
        [(BitVec.ofNat 128 2, 4), (BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] = .ok 4 :=
      switch_cons_hit scope (BitVec.ofNat 128 2) 4 1 _ hScope rfl hs2
    apply Executes.next
    · change (match evalSwitchBranches .i8 scope 1
          [(BitVec.ofNat 128 2, 4), (BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] with
        | .error k => StepResult.fault k
        | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
      rw [hSw]
    apply Executes.next rfl
    apply Executes.next
    · change (match writePlace [.immediate none,
          .immediate (some (.scalar ⟨.i8, false, scope⟩)), .immediate (some (.bool incPriv)),
          .immediate (some (.scalar ⟨.i8, false, vis⟩)), .immediate (some (.bool om)),
          .immediate (some (.bool on_)), .immediate (some (.bool tm)),
          .immediate none, .dead, .dead]
          entryMemory 7 (.int .i8 false) (.scalar ⟨.i8, false, vis⟩) with
        | .error k => StepResult.fault k
        | .ok (ls, m) => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 4, stmtIdx := 2, locals := ls }],
            callerMem := ⟨[]⟩, mem := m } : State)) = _
      unfold writePlace
      rw [checkVal_i8 vis hVis]
      rfl
    have hCmp := cmp_vis_eq_0 vis hVis
    apply Executes.next
    · change (match (match evalBinOp .eq (.scalar ⟨.i8, false, vis⟩)
            (.scalar ⟨.i8, false, BitVec.ofNat 128 0⟩) with
          | .error k => Except.error k
          | .ok res => Except.ok (res, ([LocalSlot.immediate none,
              LocalSlot.immediate (some (.scalar ⟨.i8, false, scope⟩)), LocalSlot.immediate (some (.bool incPriv)),
              LocalSlot.immediate (some (.scalar ⟨.i8, false, vis⟩)), LocalSlot.immediate (some (.bool om)),
              LocalSlot.immediate (some (.bool on_)), LocalSlot.immediate (some (.bool tm)),
              LocalSlot.immediate none, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
        | .error k => StepResult.fault k
        | .ok (val, ls, m) =>
          match writePlace ls m 0 .bool val with
          | .error k => StepResult.fault k
          | .ok (ls', m') => StepResult.step ({
              frames := [{ defId := 0, blockIdx := 4, stmtIdx := 3, locals := ls' }],
              callerMem := ⟨[]⟩, mem := m' } : State)) = _
      rw [hCmp]
      rfl
    apply Executes.next rfl
    apply Executes.next rfl
    exact Executes.ret rfl
  | false =>
    cases hs0 : (scope == BitVec.ofNat 128 0) with
    | true =>
      unfold Spec.expectedAccess
      rw [ite_bool_false hs2, ite_bool_true hs0]
      have hSw : evalSwitchBranches .i8 scope 1
          [(BitVec.ofNat 128 2, 4), (BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] = .ok 3 := by
        rw [switch_cons_miss scope (BitVec.ofNat 128 2) 4 1 _ hScope rfl hs2]
        exact switch_cons_hit scope (BitVec.ofNat 128 0) 3 1 _ hScope rfl hs0
      apply Executes.next
      · change (match evalSwitchBranches .i8 scope 1
            [(BitVec.ofNat 128 2, 4), (BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] with
          | .error k => StepResult.fault k
          | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
        rw [hSw]
      apply Executes.next rfl
      cases hv0 : (vis == BitVec.ofNat 128 0) with
      | true =>
        rw [ite_bool_true (rfl : (true || (vis == BitVec.ofNat 128 2)) = true)]
        have hSwV : evalSwitchBranches .i8 vis 5
            [(BitVec.ofNat 128 0, 7), (BitVec.ofNat 128 2, 7), (BitVec.ofNat 128 1, 6)] = .ok 7 :=
          switch_cons_hit vis (BitVec.ofNat 128 0) 7 5 _ hVis rfl hv0
        apply Executes.next
        · change (match evalSwitchBranches .i8 vis 5
              [(BitVec.ofNat 128 0, 7), (BitVec.ofNat 128 2, 7), (BitVec.ofNat 128 1, 6)] with
            | .error k => StepResult.fault k
            | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
          rw [hSwV]
        apply Executes.next rfl
        apply Executes.next rfl
        exact Executes.ret rfl
      | false =>
        cases hv2 : (vis == BitVec.ofNat 128 2) with
        | true =>
          rw [ite_bool_true (rfl : (false || true) = true)]
          have hSwV : evalSwitchBranches .i8 vis 5
              [(BitVec.ofNat 128 0, 7), (BitVec.ofNat 128 2, 7), (BitVec.ofNat 128 1, 6)] = .ok 7 := by
            rw [switch_cons_miss vis (BitVec.ofNat 128 0) 7 5 _ hVis rfl hv0]
            exact switch_cons_hit vis (BitVec.ofNat 128 2) 7 5 _ hVis rfl hv2
          apply Executes.next
          · change (match evalSwitchBranches .i8 vis 5
                [(BitVec.ofNat 128 0, 7), (BitVec.ofNat 128 2, 7), (BitVec.ofNat 128 1, 6)] with
              | .error k => StepResult.fault k
              | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
            rw [hSwV]
          apply Executes.next rfl
          apply Executes.next rfl
          exact Executes.ret rfl
        | false =>
          cases hv1 : (vis == BitVec.ofNat 128 1) with
          | true =>
            rw [ite_bool_false (rfl : (false || false) = false), ite_bool_true rfl]
            have hSwV : evalSwitchBranches .i8 vis 5
                [(BitVec.ofNat 128 0, 7), (BitVec.ofNat 128 2, 7), (BitVec.ofNat 128 1, 6)] = .ok 6 := by
              rw [switch_cons_miss vis (BitVec.ofNat 128 0) 7 5 _ hVis rfl hv0]
              rw [switch_cons_miss vis (BitVec.ofNat 128 2) 7 5 _ hVis rfl hv2]
              exact switch_cons_hit vis (BitVec.ofNat 128 1) 6 5 _ hVis rfl hv1
            apply Executes.next
            · change (match evalSwitchBranches .i8 vis 5
                  [(BitVec.ofNat 128 0, 7), (BitVec.ofNat 128 2, 7), (BitVec.ofNat 128 1, 6)] with
                | .error k => StepResult.fault k
                | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
              rw [hSwV]
            apply Executes.next rfl
            apply Executes.next rfl
            cases incPriv with
            | true =>
              dsimp only [Bool.true_or]
              apply Executes.next rfl
              apply Executes.next rfl
              apply Executes.next rfl
              apply Executes.next rfl
              apply Executes.next rfl
              exact Executes.ret rfl
            | false =>
              dsimp only [Bool.false_or]
              apply Executes.next rfl
              apply Executes.next rfl
              apply Executes.next rfl
              apply Executes.next rfl
              apply Executes.next rfl
              exact Executes.ret rfl
          | false =>
            rw [ite_bool_false (rfl : (false || false) = false), ite_bool_false rfl]
            have hSwV : evalSwitchBranches .i8 vis 5
                [(BitVec.ofNat 128 0, 7), (BitVec.ofNat 128 2, 7), (BitVec.ofNat 128 1, 6)] = .ok 5 := by
              rw [switch_cons_miss vis (BitVec.ofNat 128 0) 7 5 _ hVis rfl hv0]
              rw [switch_cons_miss vis (BitVec.ofNat 128 2) 7 5 _ hVis rfl hv2]
              rw [switch_cons_miss vis (BitVec.ofNat 128 1) 6 5 _ hVis rfl hv1]
              rfl
            apply Executes.next
            · change (match evalSwitchBranches .i8 vis 5
                  [(BitVec.ofNat 128 0, 7), (BitVec.ofNat 128 2, 7), (BitVec.ofNat 128 1, 6)] with
                | .error k => StepResult.fault k
                | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
              rw [hSwV]
            apply Executes.next rfl
            apply Executes.next rfl
            exact Executes.ret rfl
    | false =>
      cases hs1 : (scope == BitVec.ofNat 128 1) with
      | true =>
        unfold Spec.expectedAccess
        rw [ite_bool_false hs2, ite_bool_false hs0, ite_bool_true hs1]
        have hSw : evalSwitchBranches .i8 scope 1
            [(BitVec.ofNat 128 2, 4), (BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] = .ok 2 := by
          rw [switch_cons_miss scope (BitVec.ofNat 128 2) 4 1 _ hScope rfl hs2]
          rw [switch_cons_miss scope (BitVec.ofNat 128 0) 3 1 _ hScope rfl hs0]
          exact switch_cons_hit scope (BitVec.ofNat 128 1) 2 1 _ hScope rfl hs1
        apply Executes.next
        · change (match evalSwitchBranches .i8 scope 1
              [(BitVec.ofNat 128 2, 4), (BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] with
            | .error k => StepResult.fault k
            | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
          rw [hSw]
        apply Executes.next rfl
        cases hv0 : (vis == BitVec.ofNat 128 0) with
        | true =>
          rw [ite_bool_true rfl]
          have hSwV : evalSwitchBranches .i8 vis 11
              [(BitVec.ofNat 128 0, 14), (BitVec.ofNat 128 1, 13), (BitVec.ofNat 128 2, 12)] = .ok 14 :=
            switch_cons_hit vis (BitVec.ofNat 128 0) 14 11 _ hVis rfl hv0
          apply Executes.next
          · change (match evalSwitchBranches .i8 vis 11
                [(BitVec.ofNat 128 0, 14), (BitVec.ofNat 128 1, 13), (BitVec.ofNat 128 2, 12)] with
              | .error k => StepResult.fault k
              | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
            rw [hSwV]
          apply Executes.next rfl
          apply Executes.next rfl
          exact Executes.ret rfl
        | false =>
          cases hv1 : (vis == BitVec.ofNat 128 1) with
          | true =>
            rw [ite_bool_false rfl, ite_bool_true rfl]
            have hSwV : evalSwitchBranches .i8 vis 11
                [(BitVec.ofNat 128 0, 14), (BitVec.ofNat 128 1, 13), (BitVec.ofNat 128 2, 12)] = .ok 13 := by
              rw [switch_cons_miss vis (BitVec.ofNat 128 0) 14 11 _ hVis rfl hv0]
              exact switch_cons_hit vis (BitVec.ofNat 128 1) 13 11 _ hVis rfl hv1
            apply Executes.next
            · change (match evalSwitchBranches .i8 vis 11
                  [(BitVec.ofNat 128 0, 14), (BitVec.ofNat 128 1, 13), (BitVec.ofNat 128 2, 12)] with
                | .error k => StepResult.fault k
                | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
              rw [hSwV]
            apply Executes.next rfl
            apply Executes.next rfl
            exact Executes.ret rfl
          | false =>
            cases hv2 : (vis == BitVec.ofNat 128 2) with
            | true =>
              rw [ite_bool_false rfl, ite_bool_false rfl, ite_bool_true rfl]
              have hSwV : evalSwitchBranches .i8 vis 11
                  [(BitVec.ofNat 128 0, 14), (BitVec.ofNat 128 1, 13), (BitVec.ofNat 128 2, 12)] = .ok 12 := by
                rw [switch_cons_miss vis (BitVec.ofNat 128 0) 14 11 _ hVis rfl hv0]
                rw [switch_cons_miss vis (BitVec.ofNat 128 1) 13 11 _ hVis rfl hv1]
                exact switch_cons_hit vis (BitVec.ofNat 128 2) 12 11 _ hVis rfl hv2
              apply Executes.next
              · change (match evalSwitchBranches .i8 vis 11
                    [(BitVec.ofNat 128 0, 14), (BitVec.ofNat 128 1, 13), (BitVec.ofNat 128 2, 12)] with
                  | .error k => StepResult.fault k
                  | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
                rw [hSwV]
              apply Executes.next rfl
              apply Executes.next rfl
              cases om with
              | true =>
                dsimp only [Bool.true_or]
                apply Executes.next rfl
                apply Executes.next rfl
                apply Executes.next rfl
                apply Executes.next rfl
                apply Executes.next rfl
                exact Executes.ret rfl
              | false =>
                dsimp only [Bool.false_or]
                apply Executes.next rfl
                apply Executes.next rfl
                apply Executes.next rfl
                apply Executes.next rfl
                apply Executes.next rfl
                exact Executes.ret rfl
            | false =>
              rw [ite_bool_false rfl, ite_bool_false rfl, ite_bool_false rfl]
              have hSwV : evalSwitchBranches .i8 vis 11
                  [(BitVec.ofNat 128 0, 14), (BitVec.ofNat 128 1, 13), (BitVec.ofNat 128 2, 12)] = .ok 11 := by
                rw [switch_cons_miss vis (BitVec.ofNat 128 0) 14 11 _ hVis rfl hv0]
                rw [switch_cons_miss vis (BitVec.ofNat 128 1) 13 11 _ hVis rfl hv1]
                rw [switch_cons_miss vis (BitVec.ofNat 128 2) 12 11 _ hVis rfl hv2]
                rfl
              apply Executes.next
              · change (match evalSwitchBranches .i8 vis 11
                    [(BitVec.ofNat 128 0, 14), (BitVec.ofNat 128 1, 13), (BitVec.ofNat 128 2, 12)] with
                  | .error k => StepResult.fault k
                  | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
                rw [hSwV]
              apply Executes.next rfl
              apply Executes.next rfl
              exact Executes.ret rfl
      | false =>
        unfold Spec.expectedAccess
        rw [ite_bool_false hs2, ite_bool_false hs0, ite_bool_false hs1]
        have hSw : evalSwitchBranches .i8 scope 1
            [(BitVec.ofNat 128 2, 4), (BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] = .ok 1 := by
          rw [switch_cons_miss scope (BitVec.ofNat 128 2) 4 1 _ hScope rfl hs2]
          rw [switch_cons_miss scope (BitVec.ofNat 128 0) 3 1 _ hScope rfl hs0]
          rw [switch_cons_miss scope (BitVec.ofNat 128 1) 2 1 _ hScope rfl hs1]
          rfl
        apply Executes.next
        · change (match evalSwitchBranches .i8 scope 1
              [(BitVec.ofNat 128 2, 4), (BitVec.ofNat 128 0, 3), (BitVec.ofNat 128 1, 2)] with
            | .error k => StepResult.fault k
            | .ok bb => StepResult.step (mkState bb 0 (baseLocals scope vis incPriv om on_ tm))) = _
          rw [hSw]
        apply Executes.next rfl
        apply Executes.next rfl
        exact Executes.ret rfl

theorem totalCorrectness : Spec.canAccessContract Captured.program := by
  intro scope vis incPriv om on_ tm hScope hVis
  have hValid := valid_args scope vis incPriv om on_ tm hScope hVis
  have hLoc := initLocalsLoop_eq_entryLocals hValid (by decide) entryTail_eq
  have hRet := returns_of_entryLocals hLoc
    (executes_returns (executes_can_access scope vis incPriv om on_ tm hScope hVis))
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
