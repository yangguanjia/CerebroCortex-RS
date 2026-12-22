module
prelude
public import Expected
import Anneal.MirWp
import Anneal.AiPcc

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.AiPcc Anneal.AiPcc.AutoProve

private def entryTail : List LocalSlot :=
  [.dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead]

private theorem entryTail_eq : entryLocalsTail Captured.body_0 = entryTail := rfl

private theorem scalarWf_i32 (x : BitVec 128) (hTrunc : truncateBits .i32 x = x) :
    ScalarVal.wf ⟨.i32, false, x⟩ = true := by
  unfold ScalarVal.wf
  dsimp only
  rw [hTrunc]
  exact beq_self_eq_true x

private theorem checkVal_i32 (x : BitVec 128) (hTrunc : truncateBits .i32 x = x) :
    checkVal (.scalar ⟨.i32, false, x⟩) (.int .i32 false) = true := by
  have hWf := scalarWf_i32 x hTrunc
  dsimp only [checkVal, Val.ty?]
  rw [ite_bool_true hWf]
  rfl

private theorem valid_args (nov pe novT peT : BitVec 128)
    (hNov : truncateBits .i32 nov = nov)
    (hPe : truncateBits .i32 pe = pe)
    (hNovT : truncateBits .i32 novT = novT)
    (hPeT : truncateBits .i32 peT = peT) :
    ValidEntryArgs Captured.body_0
      [ .scalar ⟨.i32, false, nov⟩,
        .scalar ⟨.i32, false, pe⟩,
        .scalar ⟨.i32, false, novT⟩,
        .scalar ⟨.i32, false, peT⟩ ] := by
  unfold ValidEntryArgs
  dsimp only [Captured.body_0, List.drop, List.take]
  unfold checkArgsMatch
  rw [checkVal_i32 nov hNov]
  change checkArgsMatch _ _ = true
  unfold checkArgsMatch
  rw [checkVal_i32 pe hPe]
  change checkArgsMatch _ _ = true
  unfold checkArgsMatch
  rw [checkVal_i32 novT hNovT]
  change checkArgsMatch _ _ = true
  unfold checkArgsMatch
  rw [checkVal_i32 peT hPeT]
  rfl

private theorem int_ofNat_le_iff (a b : Nat) :
    (Int.ofNat a ≤ Int.ofNat b) ↔ (a ≤ b) := by
  cases a with
  | zero =>
    exact ⟨fun _ => Nat.zero_le b, fun _ => Int.NonNeg.mk b⟩
  | succ a' =>
    constructor
    · intro h
      change Int.NonNeg (Int.subNatNat b (Nat.succ a')) at h
      unfold Int.subNatNat at h
      cases hSub : Nat.succ a' - b with
      | zero => exact Nat.le_of_sub_eq_zero hSub
      | succ k => rw [hSub] at h; nomatch h
    · intro h
      change Int.NonNeg (Int.subNatNat b (Nat.succ a'))
      unfold Int.subNatNat
      rw [Nat.sub_eq_zero_of_le h]
      exact Int.NonNeg.mk _

private theorem cmp_ge (a b : BitVec 128)
    (hA : truncateBits .i32 a = a)
    (hB : truncateBits .i32 b = b) :
    evalBinOp .ge (.scalar ⟨.i32, false, a⟩) (.scalar ⟨.i32, false, b⟩) =
      .ok (.bool (decide (a.toNat ≥ b.toNat))) := by
  rw [(evalBinOp_cmp_eq .i32 false a b).2.2.2.2.2]
  rw [decodeScalar_unsigned, decodeScalar_unsigned,
      ← toNat_truncateBits, hA, ← toNat_truncateBits, hB]
  cases Nat.lt_or_ge a.toNat b.toNat with
  | inl hLt =>
    have hNot : ¬ (a.toNat ≥ b.toNat) := Nat.not_le_of_gt hLt
    have hNotI : ¬ (Int.ofNat a.toNat ≥ Int.ofNat b.toNat) := fun hi =>
      hNot ((int_ofNat_le_iff b.toNat a.toNat).mp hi)
    rw [decide_eq_false hNotI, decide_eq_false hNot]
  | inr hGe =>
    rw [decide_eq_true ((int_ofNat_le_iff b.toNat a.toNat).mpr hGe), decide_eq_true hGe]

private theorem executes_classify (nov pe novT peT : BitVec 128)
    (hNov : truncateBits .i32 nov = nov)
    (hPe : truncateBits .i32 pe = pe)
    (hNovT : truncateBits .i32 novT = novT)
    (hPeT : truncateBits .i32 peT = peT) :
    Executes Captured.body_0
      (mkState 0 0 (entryLocals Captured.body_0
        [ .scalar ⟨.i32, false, nov⟩,
          .scalar ⟨.i32, false, pe⟩,
          .scalar ⟨.i32, false, novT⟩,
          .scalar ⟨.i32, false, peT⟩ ] entryTail))
      (.scalar ⟨.i8, false, Spec.expectedQuadrant nov pe novT peT⟩) := by
  dsimp only [entryLocals, entryTail, Captured.body_0, List.map, List.append, liveUninitSlot]
  -- Block 0: stmt 0 (storageLive 5), stmt 1 (storageLive 6)
  apply Executes.next rfl
  apply Executes.next rfl
  -- Block 0: stmt 2 (_6 = copy _1)
  apply Executes.next
  · change (match writePlace [
        .immediate none,
        .immediate (some (.scalar ⟨.i32, false, nov⟩)),
        .immediate (some (.scalar ⟨.i32, false, pe⟩)),
        .immediate (some (.scalar ⟨.i32, false, novT⟩)),
        .immediate (some (.scalar ⟨.i32, false, peT⟩)),
        .immediate none, .immediate none,
        .dead, .dead, .dead, .dead, .dead, .dead, .dead]
        entryMemory 6 (.int .i32 false) (.scalar ⟨.i32, false, nov⟩) with
      | .error k => StepResult.fault k
      | .ok (ls, m) => StepResult.step ({
          frames := [{ defId := 0, blockIdx := 0, stmtIdx := 3, locals := ls }],
          callerMem := ⟨[]⟩, mem := m } : State)) = _
    unfold writePlace
    rw [checkVal_i32 nov hNov]
    rfl
  -- Block 0: stmt 3 (storageLive 7)
  apply Executes.next rfl
  -- Block 0: stmt 4 (_7 = copy _3)
  apply Executes.next
  · change (match writePlace [
        .immediate none,
        .immediate (some (.scalar ⟨.i32, false, nov⟩)),
        .immediate (some (.scalar ⟨.i32, false, pe⟩)),
        .immediate (some (.scalar ⟨.i32, false, novT⟩)),
        .immediate (some (.scalar ⟨.i32, false, peT⟩)),
        .immediate none,
        .immediate (some (.scalar ⟨.i32, false, nov⟩)),
        .immediate none,
        .dead, .dead, .dead, .dead, .dead, .dead]
        entryMemory 7 (.int .i32 false) (.scalar ⟨.i32, false, novT⟩) with
      | .error k => StepResult.fault k
      | .ok (ls, m) => StepResult.step ({
          frames := [{ defId := 0, blockIdx := 0, stmtIdx := 5, locals := ls }],
          callerMem := ⟨[]⟩, mem := m } : State)) = _
    unfold writePlace
    rw [checkVal_i32 novT hNovT]
    rfl
  -- Block 0: stmt 5 (_5 = ge _6 _7)
  have hCmpNov := cmp_ge nov novT hNov hNovT
  apply Executes.next
  · change (match (match evalBinOp .ge (.scalar ⟨.i32, false, nov⟩)
          (.scalar ⟨.i32, false, novT⟩) with
        | .error k => Except.error k
        | .ok res => Except.ok (res, ([
            LocalSlot.immediate none,
            LocalSlot.immediate (some (.scalar ⟨.i32, false, nov⟩)),
            LocalSlot.immediate (some (.scalar ⟨.i32, false, pe⟩)),
            LocalSlot.immediate (some (.scalar ⟨.i32, false, novT⟩)),
            LocalSlot.immediate (some (.scalar ⟨.i32, false, peT⟩)),
            LocalSlot.immediate none,
            LocalSlot.immediate none,
            LocalSlot.immediate none,
            LocalSlot.dead, LocalSlot.dead, LocalSlot.dead,
            LocalSlot.dead, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
      | .error k => StepResult.fault k
      | .ok (val, ls, m) =>
        match writePlace ls m 5 .bool val with
        | .error k => StepResult.fault k
        | .ok (ls', m') => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 0, stmtIdx := 6, locals := ls' }],
            callerMem := ⟨[]⟩, mem := m' } : State)) = _
    rw [hCmpNov]
    rfl
  -- Block 0: switchInt on _5
  cases Nat.lt_or_ge nov.toNat novT.toNat with
  | inr hNovGe =>
    rw [decide_eq_true hNovGe]
    -- switchInt -> Block 1, stmt 0..3
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    -- Block 1: stmt 4 (_9 = copy _2)
    apply Executes.next
    · change (match writePlace [
          .immediate none,
          .immediate (some (.scalar ⟨.i32, false, nov⟩)),
          .immediate (some (.scalar ⟨.i32, false, pe⟩)),
          .immediate (some (.scalar ⟨.i32, false, novT⟩)),
          .immediate (some (.scalar ⟨.i32, false, peT⟩)),
          .immediate none, .dead, .dead,
          .immediate none, .immediate none,
          .dead, .dead, .dead, .dead]
          entryMemory 9 (.int .i32 false) (.scalar ⟨.i32, false, pe⟩) with
        | .error k => StepResult.fault k
        | .ok (ls, m) => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 1, stmtIdx := 5, locals := ls }],
            callerMem := ⟨[]⟩, mem := m } : State)) = _
      unfold writePlace
      rw [checkVal_i32 pe hPe]
      rfl
    -- Block 1: stmt 5 (storageLive 10)
    apply Executes.next rfl
    -- Block 1: stmt 6 (_10 = copy _4)
    apply Executes.next
    · change (match writePlace [
          .immediate none,
          .immediate (some (.scalar ⟨.i32, false, nov⟩)),
          .immediate (some (.scalar ⟨.i32, false, pe⟩)),
          .immediate (some (.scalar ⟨.i32, false, novT⟩)),
          .immediate (some (.scalar ⟨.i32, false, peT⟩)),
          .immediate none, .dead, .dead,
          .immediate none,
          .immediate (some (.scalar ⟨.i32, false, pe⟩)),
          .immediate none,
          .dead, .dead, .dead]
          entryMemory 10 (.int .i32 false) (.scalar ⟨.i32, false, peT⟩) with
        | .error k => StepResult.fault k
        | .ok (ls, m) => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 1, stmtIdx := 7, locals := ls }],
            callerMem := ⟨[]⟩, mem := m } : State)) = _
      unfold writePlace
      rw [checkVal_i32 peT hPeT]
      rfl
    -- Block 1: stmt 7 (_8 = ge _9 _10)
    have hCmpPe := cmp_ge pe peT hPe hPeT
    apply Executes.next
    · change (match (match evalBinOp .ge (.scalar ⟨.i32, false, pe⟩)
            (.scalar ⟨.i32, false, peT⟩) with
          | .error k => Except.error k
          | .ok res => Except.ok (res, ([
              LocalSlot.immediate none,
              LocalSlot.immediate (some (.scalar ⟨.i32, false, nov⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, pe⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, novT⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, peT⟩)),
              LocalSlot.immediate none, LocalSlot.dead, LocalSlot.dead,
              LocalSlot.immediate none, LocalSlot.immediate none,
              LocalSlot.immediate none,
              LocalSlot.dead, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
        | .error k => StepResult.fault k
        | .ok (val, ls, m) =>
          match writePlace ls m 8 .bool val with
          | .error k => StepResult.fault k
          | .ok (ls', m') => StepResult.step ({
              frames := [{ defId := 0, blockIdx := 1, stmtIdx := 8, locals := ls' }],
              callerMem := ⟨[]⟩, mem := m' } : State)) = _
      rw [hCmpPe]
      rfl
    cases Nat.lt_or_ge pe.toNat peT.toNat with
    | inr hPeGe =>
      rw [decide_eq_true hPeGe]
      unfold Spec.expectedQuadrant
      rw [ite_prop_true hNovGe, ite_prop_true hPeGe]
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      exact Executes.ret rfl
    | inl hPeLt =>
      have hNotPeGe : ¬ (pe.toNat ≥ peT.toNat) := Nat.not_le_of_gt hPeLt
      rw [decide_eq_false hNotPeGe]
      unfold Spec.expectedQuadrant
      rw [ite_prop_true hNovGe, ite_prop_false hNotPeGe]
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      exact Executes.ret rfl
  | inl hNovLt =>
    have hNotNovGe : ¬ (nov.toNat ≥ novT.toNat) := Nat.not_le_of_gt hNovLt
    rw [decide_eq_false hNotNovGe]
    -- switchInt -> Block 5, stmt 0..3
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    -- Block 5: stmt 4 (_12 = copy _2)
    apply Executes.next
    · change (match writePlace [
          .immediate none,
          .immediate (some (.scalar ⟨.i32, false, nov⟩)),
          .immediate (some (.scalar ⟨.i32, false, pe⟩)),
          .immediate (some (.scalar ⟨.i32, false, novT⟩)),
          .immediate (some (.scalar ⟨.i32, false, peT⟩)),
          .immediate none, .dead, .dead,
          .dead, .dead, .dead,
          .immediate none, .immediate none, .dead]
          entryMemory 12 (.int .i32 false) (.scalar ⟨.i32, false, pe⟩) with
        | .error k => StepResult.fault k
        | .ok (ls, m) => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 5, stmtIdx := 5, locals := ls }],
            callerMem := ⟨[]⟩, mem := m } : State)) = _
      unfold writePlace
      rw [checkVal_i32 pe hPe]
      rfl
    -- Block 5: stmt 5 (storageLive 13)
    apply Executes.next rfl
    -- Block 5: stmt 6 (_13 = copy _4)
    apply Executes.next
    · change (match writePlace [
          .immediate none,
          .immediate (some (.scalar ⟨.i32, false, nov⟩)),
          .immediate (some (.scalar ⟨.i32, false, pe⟩)),
          .immediate (some (.scalar ⟨.i32, false, novT⟩)),
          .immediate (some (.scalar ⟨.i32, false, peT⟩)),
          .immediate none, .dead, .dead,
          .dead, .dead, .dead,
          .immediate none,
          .immediate (some (.scalar ⟨.i32, false, pe⟩)),
          .immediate none]
          entryMemory 13 (.int .i32 false) (.scalar ⟨.i32, false, peT⟩) with
        | .error k => StepResult.fault k
        | .ok (ls, m) => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 5, stmtIdx := 7, locals := ls }],
            callerMem := ⟨[]⟩, mem := m } : State)) = _
      unfold writePlace
      rw [checkVal_i32 peT hPeT]
      rfl
    -- Block 5: stmt 7 (_11 = ge _12 _13)
    have hCmpPe := cmp_ge pe peT hPe hPeT
    apply Executes.next
    · change (match (match evalBinOp .ge (.scalar ⟨.i32, false, pe⟩)
            (.scalar ⟨.i32, false, peT⟩) with
          | .error k => Except.error k
          | .ok res => Except.ok (res, ([
              LocalSlot.immediate none,
              LocalSlot.immediate (some (.scalar ⟨.i32, false, nov⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, pe⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, novT⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, peT⟩)),
              LocalSlot.immediate none, LocalSlot.dead, LocalSlot.dead,
              LocalSlot.dead, LocalSlot.dead, LocalSlot.dead,
              LocalSlot.immediate none, LocalSlot.immediate none,
              LocalSlot.immediate none] : List LocalSlot), entryMemory)) with
        | .error k => StepResult.fault k
        | .ok (val, ls, m) =>
          match writePlace ls m 11 .bool val with
          | .error k => StepResult.fault k
          | .ok (ls', m') => StepResult.step ({
              frames := [{ defId := 0, blockIdx := 5, stmtIdx := 8, locals := ls' }],
              callerMem := ⟨[]⟩, mem := m' } : State)) = _
      rw [hCmpPe]
      rfl
    cases Nat.lt_or_ge pe.toNat peT.toNat with
    | inr hPeGe =>
      rw [decide_eq_true hPeGe]
      unfold Spec.expectedQuadrant
      rw [ite_prop_false hNotNovGe, ite_prop_true hPeGe]
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      exact Executes.ret rfl
    | inl hPeLt =>
      have hNotPeGe : ¬ (pe.toNat ≥ peT.toNat) := Nat.not_le_of_gt hPeLt
      rw [decide_eq_false hNotPeGe]
      unfold Spec.expectedQuadrant
      rw [ite_prop_false hNotNovGe, ite_prop_false hNotPeGe]
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      exact Executes.ret rfl

private theorem expectedQuadrant_bounds (nov pe novT peT : BitVec 128) :
    (Spec.expectedQuadrant nov pe novT peT).toNat ≤ 3 := by
  unfold Spec.expectedQuadrant
  cases Nat.lt_or_ge nov.toNat novT.toNat with
  | inr hNovGe =>
    rw [ite_prop_true hNovGe]
    cases Nat.lt_or_ge pe.toNat peT.toNat with
    | inr hPeGe => rw [ite_prop_true hPeGe]; decide
    | inl hPeLt => rw [ite_prop_false (Nat.not_le_of_gt hPeLt)]; decide
  | inl hNovLt =>
    rw [ite_prop_false (Nat.not_le_of_gt hNovLt)]
    cases Nat.lt_or_ge pe.toNat peT.toNat with
    | inr hPeGe => rw [ite_prop_true hPeGe]; decide
    | inl hPeLt => rw [ite_prop_false (Nat.not_le_of_gt hPeLt)]; decide

theorem totalCorrectness : Spec.classifyQuadrantContract Captured.program := by
  intro nov pe novT peT hNov hPe hNovT hPeT
  have hBound := expectedQuadrant_bounds nov pe novT peT
  have hValid := valid_args nov pe novT peT hNov hPe hNovT hPeT
  have hLoc := initLocalsLoop_eq_entryLocals hValid (by decide) entryTail_eq
  have hRet := returns_of_entryLocals hLoc
    (executes_returns (executes_classify nov pe novT peT hNov hPe hNovT hPeT))
  exact ⟨hBound, behavior_of_returns
    (p := Captured.program) (defId := 0) (body := Captured.body_0)
    rfl rfl hValid hRet rfl⟩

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
