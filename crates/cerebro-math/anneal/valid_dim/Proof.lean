module
prelude
public import Expected
import Anneal.MirWp
import Anneal.AiPcc

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.AiPcc Anneal.AiPcc.AutoProve

private def entryTail : List LocalSlot := [.dead]
private theorem entryTail_eq : entryLocalsTail Captured.body_0 = entryTail := rfl

private theorem scalarWf_i32 (d : BitVec 128) (hTrunc : truncateBits .i32 d = d) :
    ScalarVal.wf ⟨.i32, false, d⟩ = true := by
  unfold ScalarVal.wf
  dsimp only
  rw [hTrunc]
  exact beq_self_eq_true d

private theorem checkVal_i32 (d : BitVec 128) (hTrunc : truncateBits .i32 d = d) :
    checkVal (.scalar ⟨.i32, false, d⟩) (.int .i32 false) = true := by
  have hWf := scalarWf_i32 d hTrunc
  dsimp only [checkVal, Val.ty?]
  rw [ite_bool_true hWf]
  rfl

private theorem valid_args (d : BitVec 128) (hTrunc : truncateBits .i32 d = d) :
    ValidEntryArgs Captured.body_0 [.scalar ⟨.i32, false, d⟩] := by
  unfold ValidEntryArgs checkArgsMatch
  dsimp only [Captured.body_0, List.drop, List.take]
  rw [checkVal_i32 d hTrunc]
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

private theorem cmp_eq_384 (d : BitVec 128) (hTrunc : truncateBits .i32 d = d) :
    (decodeScalar ⟨.i32, false, d⟩ == decodeScalar ⟨.i32, false, BitVec.ofNat 128 384⟩) =
      (d == BitVec.ofNat 128 384) := by
  rw [decodeScalar_unsigned, ← toNat_truncateBits, hTrunc]
  have h384 : decodeScalar ⟨.i32, false, BitVec.ofNat 128 384⟩ = Int.ofNat 384 := by decide
  rw [h384]
  exact int_ofNat_beq_bv d 384 (by decide)

private theorem executes_valid_dim (d : BitVec 128) (hTrunc : truncateBits .i32 d = d) :
    Executes Captured.body_0
      (mkState 0 0 (entryLocals Captured.body_0 [.scalar ⟨.i32, false, d⟩] entryTail))
      (.bool (d == BitVec.ofNat 128 384)) := by
  dsimp only [entryLocals, entryTail, Captured.body_0, List.map, List.append, liveUninitSlot]
  apply Executes.next rfl
  apply Executes.next
  · change (match writePlace [.immediate none, .immediate (some (.scalar ⟨.i32, false, d⟩)), .immediate none]
        entryMemory 2 (.int .i32 false) (.scalar ⟨.i32, false, d⟩) with
      | .error k => StepResult.fault k
      | .ok (ls, m) => StepResult.step ({
          frames := [{ defId := 0, blockIdx := 0, stmtIdx := 2, locals := ls }],
          callerMem := ⟨[]⟩, mem := m } : State)) = _
    unfold writePlace
    rw [checkVal_i32 d hTrunc]
    rfl
  have hCmp :
      evalBinOp .eq (.scalar ⟨.i32, false, d⟩) (.scalar ⟨.i32, false, BitVec.ofNat 128 384⟩) =
        .ok (.bool (d == BitVec.ofNat 128 384)) := by
    rw [(evalBinOp_cmp_eq .i32 false d (BitVec.ofNat 128 384)).1, cmp_eq_384 d hTrunc]
  apply Executes.next
  · change (match (match evalBinOp .eq (.scalar ⟨.i32, false, d⟩)
          (.scalar ⟨.i32, false, BitVec.ofNat 128 384⟩) with
        | .error k => Except.error k
        | .ok res => Except.ok (res, ([LocalSlot.immediate none,
            LocalSlot.immediate (some (.scalar ⟨.i32, false, d⟩)), LocalSlot.immediate none] : List LocalSlot), entryMemory)) with
      | .error k => StepResult.fault k
      | .ok (val, ls, m) =>
        match writePlace ls m 0 .bool val with
        | .error k => StepResult.fault k
        | .ok (ls', m') => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 0, stmtIdx := 3, locals := ls' }],
            callerMem := ⟨[]⟩, mem := m' } : State)) = _
    rw [hCmp]
    rfl
  apply Executes.next rfl
  exact Executes.ret rfl

theorem totalCorrectness : Spec.validDimContract Captured.program := by
  intro d hTrunc
  have hValid := valid_args d hTrunc
  have hLoc := initLocalsLoop_eq_entryLocals hValid (by decide) entryTail_eq
  have hRet := returns_of_entryLocals hLoc (executes_returns (executes_valid_dim d hTrunc))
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
