module
prelude
public import Expected
import Anneal.MirWp
import Anneal.AiPcc

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.AiPcc Anneal.AiPcc.AutoProve

private def entryTail : List LocalSlot := [.dead, .dead, .dead, .dead]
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

private theorem valid_args (x : BitVec 128) (hTrunc : truncateBits .i32 x = x) :
    ValidEntryArgs Captured.body_0 [.scalar ⟨.i32, false, x⟩] := by
  unfold ValidEntryArgs checkArgsMatch
  dsimp only [Captured.body_0, List.drop, List.take]
  rw [checkVal_i32 x hTrunc]
  rfl

private theorem int_ofNat_lt_iff (a b : Nat) :
    (Int.ofNat a < Int.ofNat b) ↔ (a < b) := by
  constructor
  · intro h
    change Int.NonNeg (Int.subNatNat b (Nat.succ a)) at h
    unfold Int.subNatNat at h
    cases hSub : Nat.succ a - b with
    | zero => exact Nat.le_of_sub_eq_zero hSub
    | succ k => rw [hSub] at h; nomatch h
  · intro h
    change Int.NonNeg (Int.subNatNat b (Nat.succ a))
    unfold Int.subNatNat
    rw [Nat.sub_eq_zero_of_le h]
    exact Int.NonNeg.mk _

private theorem cmp_lt_8500 (x : BitVec 128) (hTrunc : truncateBits .i32 x = x) :
    evalBinOp .lt (.scalar ⟨.i32, false, x⟩) (.scalar ⟨.i32, false, BitVec.ofNat 128 8500⟩) =
      .ok (.bool (decide (x.toNat < 8500))) := by
  rw [(evalBinOp_cmp_eq .i32 false x (BitVec.ofNat 128 8500)).2.2.1]
  rw [decodeScalar_unsigned, ← toNat_truncateBits, hTrunc]
  have hMin : decodeScalar ⟨.i32, false, BitVec.ofNat 128 8500⟩ = Int.ofNat 8500 := by decide
  rw [hMin]
  cases Nat.lt_or_ge x.toNat 8500 with
  | inl h =>
    rw [decide_eq_true ((int_ofNat_lt_iff x.toNat 8500).mpr h), decide_eq_true h]
  | inr h =>
    have hNot : ¬ (x.toNat < 8500) := Nat.not_lt_of_ge h
    have hNotI : ¬ (Int.ofNat x.toNat < Int.ofNat 8500) := fun hi =>
      hNot ((int_ofNat_lt_iff x.toNat 8500).mp hi)
    rw [decide_eq_false hNotI, decide_eq_false hNot]

private theorem cmp_gt_9950 (x : BitVec 128) (hTrunc : truncateBits .i32 x = x) :
    evalBinOp .gt (.scalar ⟨.i32, false, x⟩) (.scalar ⟨.i32, false, BitVec.ofNat 128 9950⟩) =
      .ok (.bool (decide (9950 < x.toNat))) := by
  rw [(evalBinOp_cmp_eq .i32 false x (BitVec.ofNat 128 9950)).2.2.2.2.1]
  rw [decodeScalar_unsigned, ← toNat_truncateBits, hTrunc]
  have hMax : decodeScalar ⟨.i32, false, BitVec.ofNat 128 9950⟩ = Int.ofNat 9950 := by decide
  rw [hMax]
  cases Nat.lt_or_ge 9950 x.toNat with
  | inl h =>
    rw [decide_eq_true ((int_ofNat_lt_iff 9950 x.toNat).mpr h), decide_eq_true h]
  | inr h =>
    have hNot : ¬ (9950 < x.toNat) := Nat.not_lt_of_ge h
    have hNotI : ¬ (Int.ofNat 9950 < Int.ofNat x.toNat) := fun hi =>
      hNot ((int_ofNat_lt_iff 9950 x.toNat).mp hi)
    rw [decide_eq_false hNotI, decide_eq_false hNot]

private theorem executes_clamp (x : BitVec 128) (hTrunc : truncateBits .i32 x = x) :
    Executes Captured.body_0
      (mkState 0 0 (entryLocals Captured.body_0 [.scalar ⟨.i32, false, x⟩] entryTail))
      (.scalar ⟨.i32, false, Spec.expectedAlphaClamp x⟩) := by
  dsimp only [entryLocals, entryTail, Captured.body_0, List.map, List.append, liveUninitSlot]
  apply Executes.next rfl
  apply Executes.next rfl
  apply Executes.next
  · change (match writePlace [.immediate none, .immediate (some (.scalar ⟨.i32, false, x⟩)),
        .immediate none, .immediate none, .dead, .dead]
        entryMemory 3 (.int .i32 false) (.scalar ⟨.i32, false, x⟩) with
      | .error k => StepResult.fault k
      | .ok (ls, m) => StepResult.step ({
          frames := [{ defId := 0, blockIdx := 0, stmtIdx := 3, locals := ls }],
          callerMem := ⟨[]⟩, mem := m } : State)) = _
    unfold writePlace
    rw [checkVal_i32 x hTrunc]
    rfl
  have hCmp1 := cmp_lt_8500 x hTrunc
  apply Executes.next
  · change (match (match evalBinOp .lt (.scalar ⟨.i32, false, x⟩)
          (.scalar ⟨.i32, false, BitVec.ofNat 128 8500⟩) with
        | .error k => Except.error k
        | .ok res => Except.ok (res, ([LocalSlot.immediate none, LocalSlot.immediate (some (.scalar ⟨.i32, false, x⟩)),
            LocalSlot.immediate none, LocalSlot.immediate none, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
      | .error k => StepResult.fault k
      | .ok (val, ls, m) =>
        match writePlace ls m 2 .bool val with
        | .error k => StepResult.fault k
        | .ok (ls', m') => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 0, stmtIdx := 4, locals := ls' }],
            callerMem := ⟨[]⟩, mem := m' } : State)) = _
    rw [hCmp1]
    rfl
  cases Nat.lt_or_ge x.toNat 8500 with
  | inl hLt =>
    rw [decide_eq_true hLt]
    unfold Spec.expectedAlphaClamp
    rw [ite_prop_true hLt]
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    exact Executes.ret rfl
  | inr hGe =>
    have hNotLt : ¬ (x.toNat < 8500) := Nat.not_lt_of_ge hGe
    rw [decide_eq_false hNotLt]
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next rfl
    apply Executes.next
    · change (match writePlace [.immediate none, .immediate (some (.scalar ⟨.i32, false, x⟩)),
          .immediate none, .dead, .immediate none, .immediate none]
          entryMemory 5 (.int .i32 false) (.scalar ⟨.i32, false, x⟩) with
        | .error k => StepResult.fault k
        | .ok (ls, m) => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 2, stmtIdx := 4, locals := ls }],
            callerMem := ⟨[]⟩, mem := m } : State)) = _
      unfold writePlace
      rw [checkVal_i32 x hTrunc]
      rfl
    have hCmp2 := cmp_gt_9950 x hTrunc
    apply Executes.next
    · change (match (match evalBinOp .gt (.scalar ⟨.i32, false, x⟩)
            (.scalar ⟨.i32, false, BitVec.ofNat 128 9950⟩) with
          | .error k => Except.error k
          | .ok res => Except.ok (res, ([LocalSlot.immediate none, LocalSlot.immediate (some (.scalar ⟨.i32, false, x⟩)),
              LocalSlot.immediate none, LocalSlot.dead, LocalSlot.immediate none, LocalSlot.immediate none] : List LocalSlot), entryMemory)) with
        | .error k => StepResult.fault k
        | .ok (val, ls, m) =>
          match writePlace ls m 4 .bool val with
          | .error k => StepResult.fault k
          | .ok (ls', m') => StepResult.step ({
              frames := [{ defId := 0, blockIdx := 2, stmtIdx := 5, locals := ls' }],
              callerMem := ⟨[]⟩, mem := m' } : State)) = _
      rw [hCmp2]
      rfl
    cases Nat.lt_or_ge 9950 x.toNat with
    | inl hGt =>
      rw [decide_eq_true hGt]
      unfold Spec.expectedAlphaClamp
      rw [ite_prop_false hNotLt, ite_prop_true hGt]
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      exact Executes.ret rfl
    | inr hLe =>
      have hNotGt : ¬ (9950 < x.toNat) := Nat.not_lt_of_ge hLe
      rw [decide_eq_false hNotGt]
      unfold Spec.expectedAlphaClamp
      rw [ite_prop_false hNotLt, ite_prop_false hNotGt]
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next
      · change (match writePlace [.immediate none, .immediate (some (.scalar ⟨.i32, false, x⟩)),
            .immediate none, .dead, .immediate none, .dead]
            entryMemory 0 (.int .i32 false) (.scalar ⟨.i32, false, x⟩) with
          | .error k => StepResult.fault k
          | .ok (ls, m) => StepResult.step ({
              frames := [{ defId := 0, blockIdx := 4, stmtIdx := 2, locals := ls }],
              callerMem := ⟨[]⟩, mem := m } : State)) = _
        unfold writePlace
        rw [checkVal_i32 x hTrunc]
        rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      apply Executes.next rfl
      exact Executes.ret rfl

private theorem expectedAlphaClamp_bounds (x : BitVec 128) :
    8500 ≤ (Spec.expectedAlphaClamp x).toNat ∧ (Spec.expectedAlphaClamp x).toNat ≤ 9950 := by
  unfold Spec.expectedAlphaClamp
  cases Nat.lt_or_ge x.toNat 8500 with
  | inl hLt =>
    rw [ite_prop_true hLt]
    exact ⟨by decide, by decide⟩
  | inr hGe =>
    rw [ite_prop_false (Nat.not_lt_of_ge hGe)]
    cases Nat.lt_or_ge 9950 x.toNat with
    | inl hGt =>
      rw [ite_prop_true hGt]
      exact ⟨by decide, by decide⟩
    | inr hLe =>
      rw [ite_prop_false (Nat.not_lt_of_ge hLe)]
      exact ⟨hGe, hLe⟩

theorem totalCorrectness : Spec.homeostaticClampAlphaContract Captured.program := by
  intro x hTrunc
  have ⟨hLo, hHi⟩ := expectedAlphaClamp_bounds x
  have hValid := valid_args x hTrunc
  have hLoc := initLocalsLoop_eq_entryLocals hValid (by decide) entryTail_eq
  have hRet := returns_of_entryLocals hLoc (executes_returns (executes_clamp x hTrunc))
  exact ⟨hLo, hHi, behavior_of_returns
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
