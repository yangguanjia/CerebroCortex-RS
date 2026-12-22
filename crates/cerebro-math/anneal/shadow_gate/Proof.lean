module
prelude
public import Expected
import Anneal.MirWp
import Anneal.AiPcc

namespace Proof

open Trusted.MirAst Trusted.MirSemantics Anneal.MirWp Anneal.AiPcc Anneal.AiPcc.AutoProve

private def entryTail : List LocalSlot :=
  [.dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead]

private theorem entryTail_eq : entryLocalsTail Captured.body_0 = entryTail := rfl

private theorem scalarWf_of_trunc (w : IntWidth) (x : BitVec 128) (hTrunc : truncateBits w x = x) :
    ScalarVal.wf ⟨w, false, x⟩ = true := by
  unfold ScalarVal.wf
  dsimp only
  rw [hTrunc]
  exact beq_self_eq_true x

private theorem checkVal_i32 (x : BitVec 128) (hTrunc : truncateBits .i32 x = x) :
    checkVal (.scalar ⟨.i32, false, x⟩) (.int .i32 false) = true := by
  have hWf := scalarWf_of_trunc .i32 x hTrunc
  dsimp only [checkVal, Val.ty?]
  rw [ite_bool_true hWf]
  rfl

private theorem checkVal_i64 (x : BitVec 128) (hTrunc : truncateBits .i64 x = x) :
    checkVal (.scalar ⟨.i64, false, x⟩) (.int .i64 false) = true := by
  have hWf := scalarWf_of_trunc .i64 x hTrunc
  dsimp only [checkVal, Val.ty?]
  rw [ite_bool_true hWf]
  rfl

private theorem checkVal_i32_elim {v : Val}
    (h : checkVal v (.int .i32 false) = true) :
    ∃ x : BitVec 128, v = .scalar ⟨.i32, false, x⟩ ∧ truncateBits .i32 x = x := by
  cases v with
  | scalar s =>
    cases s with
    | mk w signed bits =>
      dsimp only [checkVal, Val.ty?] at h
      cases hWf : ScalarVal.wf ⟨w, signed, bits⟩ with
      | false => rw [ite_bool_false hWf] at h; cases h
      | true =>
        rw [ite_bool_true hWf] at h
        cases w <;> cases signed <;> try (cases h)
        unfold ScalarVal.wf at hWf
        dsimp only at hWf
        exact ⟨bits, rfl, eq_of_beq hWf⟩
  | enumVal ety variant =>
    dsimp only [checkVal, Val.ty?] at h
    cases hb : (enumAdmitted ety && variant.blt ety.discriminants.length) with
    | false => rw [ite_bool_false hb] at h; cases h
    | true => rw [ite_bool_true hb] at h; cases h
  | tuple fields =>
    dsimp only [checkVal, Val.ty?] at h
    cases fields with
    | nil => cases h
    | cons a rest =>
      cases a with
      | scalar sv =>
        cases rest with
        | nil => cases h
        | cons b rest2 =>
          cases b with
          | bool _ =>
            cases rest2 with
            | nil =>
              dsimp only at h
              cases hWf : sv.wf with
              | false => rw [ite_bool_false hWf] at h; cases h
              | true => rw [ite_bool_true hWf] at h; cases h
            | cons _ _ => cases h
          | _ => cases h
      | _ => cases h
  | _ => cases h

private theorem valid_args (sPe aPe sRank aRank l5 : BitVec 128)
    (hS : truncateBits .i32 sPe = sPe)
    (hA : truncateBits .i32 aPe = aPe)
    (hSR : truncateBits .i32 sRank = sRank)
    (hAR : truncateBits .i32 aRank = aRank)
    (hL5 : truncateBits .i32 l5 = l5) :
    ValidEntryArgs Captured.body_0
      [ .scalar ⟨.i32, false, sPe⟩,
        .scalar ⟨.i32, false, aPe⟩,
        .scalar ⟨.i32, false, sRank⟩,
        .scalar ⟨.i32, false, aRank⟩,
        .scalar ⟨.i32, false, l5⟩ ] := by
  unfold ValidEntryArgs
  dsimp only [Captured.body_0, List.drop, List.take, List.append]
  unfold checkArgsMatch; rw [checkVal_i32 sPe hS]
  change checkArgsMatch _ _ = true
  unfold checkArgsMatch; rw [checkVal_i32 aPe hA]
  change checkArgsMatch _ _ = true
  unfold checkArgsMatch; rw [checkVal_i32 sRank hSR]
  change checkArgsMatch _ _ = true
  unfold checkArgsMatch; rw [checkVal_i32 aRank hAR]
  change checkArgsMatch _ _ = true
  unfold checkArgsMatch; rw [checkVal_i32 l5 hL5]
  rfl

private theorem int_ofNat_le_iff (a b : Nat) :
    (Int.ofNat a ≤ Int.ofNat b) ↔ (a ≤ b) := by
  cases a with
  | zero => exact ⟨fun _ => Nat.zero_le b, fun _ => Int.NonNeg.mk b⟩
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

private theorem toNat_lt_i32 (x : BitVec 128) (hX : truncateBits .i32 x = x) :
    x.toNat < 4294967296 := by
  have hMod : (truncateBits .i32 x).toNat = x.toNat % 4294967296 := by
    rw [toNat_truncateBits]; rfl
  rw [hX] at hMod
  rw [hMod]
  exact Nat.mod_lt _ (by decide)

private theorem bv128_toNat_ofNat_of_lt (n : Nat) (hn : n < 18446744073709551616) :
    (BitVec.ofNat 128 n).toNat = n := by
  have hn128 : n < 2 ^ 128 := Nat.lt_trans hn (by decide)
  change n % (2 ^ 128) = n
  exact Nat.mod_eq_of_lt hn128

private theorem trunc_i64_of_lt (n : Nat) (hn : n < 18446744073709551616) :
    truncateBits .i64 (BitVec.ofNat 128 n) = BitVec.ofNat 128 n := by
  apply bitVec_eq_of_toNat_eq
  rw [toNat_truncateBits, bv128_toNat_ofNat_of_lt n hn]
  exact Nat.mod_eq_of_lt hn

private theorem trunc_i64_of_i32 (x : BitVec 128) (hX : truncateBits .i32 x = x) :
    truncateBits .i64 x = x := by
  have hLt : x.toNat < 18446744073709551616 := Nat.lt_trans (toNat_lt_i32 x hX) (by decide)
  have hEq : x = BitVec.ofNat 128 x.toNat :=
    bitVec_eq_of_toNat_eq (bv128_toNat_ofNat_of_lt x.toNat hLt).symm
  rw [hEq]
  exact trunc_i64_of_lt x.toNat hLt

private theorem cast_i32_to_i64 (x : BitVec 128) (hX : truncateBits .i32 x = x) :
    evalIntToIntCast (.scalar ⟨.i32, false, x⟩) (.int .i64 false) =
      .ok (.scalar ⟨.i64, false, x⟩) := by
  unfold evalIntToIntCast intLikeBits
  dsimp only
  rw [decodeScalar_unsigned, ← toNat_truncateBits, hX]
  change Except.ok (Val.scalar ⟨.i64, false, truncateBits .i64 (BitVec.ofNat 128 x.toNat)⟩) = _
  have hLt : x.toNat < 18446744073709551616 := Nat.lt_trans (toNat_lt_i32 x hX) (by decide)
  have hEq : BitVec.ofNat 128 x.toNat = x :=
    bitVec_eq_of_toNat_eq (bv128_toNat_ofNat_of_lt x.toNat hLt)
  rw [hEq, trunc_i64_of_i32 x hX]

private theorem mul_i64_const (x : BitVec 128) (hX : truncateBits .i32 x = x) (k : Nat)
    (hk : k ≤ 100) :
    evalBinOp .mul (.scalar ⟨.i64, false, x⟩) (.scalar ⟨.i64, false, BitVec.ofNat 128 k⟩) =
      .ok (.scalar ⟨.i64, false, BitVec.ofNat 128 (x.toNat * k)⟩) := by
  have hLtX := toNat_lt_i32 x hX
  have hProdLt : x.toNat * k < 18446744073709551616 := by
    have h1 : x.toNat * k ≤ 4294967295 * 100 := Nat.mul_le_mul (Nat.le_of_lt_succ hLtX) hk
    exact Nat.lt_of_le_of_lt h1 (by decide)
  have hKlt : k < 18446744073709551616 := Nat.lt_of_le_of_lt hk (by decide)
  have hTruncK : truncateBits .i64 (BitVec.ofNat 128 k) = BitVec.ofNat 128 k :=
    trunc_i64_of_lt k hKlt
  have hTruncX : truncateBits .i64 x = x := trunc_i64_of_i32 x hX
  have hKtoNat : (BitVec.ofNat 128 k).toNat = k := bv128_toNat_ofNat_of_lt k hKlt
  unfold evalBinOp evalArithOp
  dsimp only
  rw [decodeScalar_unsigned, decodeScalar_unsigned, ← toNat_truncateBits, hTruncX,
      ← toNat_truncateBits, hTruncK, hKtoNat]
  rw [ite_bool_false (by decide), ite_bool_false (by decide),
      ite_bool_false (Bool.false_and _)]
  have hff : (false && false) = false := rfl
  rw [hff, ite_bool_false (Bool.false_and _)]
  unfold truncateScalar
  dsimp only
  rw [ite_bool_false rfl]
  dsimp only
  have hUnch : BinOp.mul.isUnchecked = false := rfl
  rw [hUnch, ite_bool_false (Bool.and_false _)]
  rw [ite_bool_false (by decide)]
  change Except.ok (Val.scalar ⟨.i64, false,
      truncateBits .i64 (bvOfInt 128 (Int.ofNat (x.toNat * k)))⟩) = _
  have hBv : bvOfInt 128 (Int.ofNat (x.toNat * k)) = BitVec.ofNat 128 (x.toNat * k) := by
    unfold bvOfInt intEmod
    change BitVec.ofNat 128 ((x.toNat * k) % Nat.pow 2 128) = BitVec.ofNat 128 (x.toNat * k)
    rw [Nat.mod_eq_of_lt (Nat.lt_trans hProdLt (by decide))]
  rw [hBv, trunc_i64_of_lt (x.toNat * k) hProdLt]

private theorem cmp_eq_zero (x : BitVec 128) (hX : truncateBits .i32 x = x) :
    evalBinOp .eq (.scalar ⟨.i32, false, x⟩) (.scalar ⟨.i32, false, BitVec.ofNat 128 0⟩) =
      .ok (.bool (decide (x.toNat = 0))) := by
  rw [(evalBinOp_cmp_eq .i32 false x (BitVec.ofNat 128 0)).1]
  rw [decodeScalar_unsigned, ← toNat_truncateBits, hX]
  have h0 : decodeScalar ⟨.i32, false, BitVec.ofNat 128 0⟩ = Int.ofNat 0 := by decide
  rw [h0]
  cases hZ : x.toNat with
  | zero => rfl
  | succ k => rfl

private theorem cmp_ge_i32 (a b : BitVec 128)
    (hA : truncateBits .i32 a = a) (hB : truncateBits .i32 b = b) :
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

private theorem cmp_gt_zero (x : BitVec 128) (hX : truncateBits .i32 x = x) :
    evalBinOp .gt (.scalar ⟨.i32, false, x⟩) (.scalar ⟨.i32, false, BitVec.ofNat 128 0⟩) =
      .ok (.bool (decide (x.toNat > 0))) := by
  rw [(evalBinOp_cmp_eq .i32 false x (BitVec.ofNat 128 0)).2.2.2.2.1]
  rw [decodeScalar_unsigned, ← toNat_truncateBits, hX]
  have h0 : decodeScalar ⟨.i32, false, BitVec.ofNat 128 0⟩ = Int.ofNat 0 := by decide
  rw [h0]
  cases Nat.eq_zero_or_pos x.toNat with
  | inl hZero => rw [hZero]; rfl
  | inr hPos =>
    rw [decide_eq_true ((int_ofNat_lt_iff 0 x.toNat).mpr hPos), decide_eq_true hPos]

private theorem cmp_le_i64_nat (a b : Nat)
    (ha : a < 18446744073709551616) (hb : b < 18446744073709551616) :
    evalBinOp .le (.scalar ⟨.i64, false, BitVec.ofNat 128 a⟩)
      (.scalar ⟨.i64, false, BitVec.ofNat 128 b⟩) =
      .ok (.bool (decide (a ≤ b))) := by
  rw [(evalBinOp_cmp_eq .i64 false (BitVec.ofNat 128 a) (BitVec.ofNat 128 b)).2.2.2.1]
  rw [decodeScalar_unsigned, decodeScalar_unsigned,
      ← toNat_truncateBits, trunc_i64_of_lt a ha,
      ← toNat_truncateBits, trunc_i64_of_lt b hb]
  rw [bv128_toNat_ofNat_of_lt a ha, bv128_toNat_ofNat_of_lt b hb]
  cases Nat.lt_or_ge b a with
  | inl hLt =>
    have hNot : ¬ (a ≤ b) := Nat.not_le_of_gt hLt
    have hNotI : ¬ (Int.ofNat a ≤ Int.ofNat b) := fun hi => hNot ((int_ofNat_le_iff a b).mp hi)
    rw [decide_eq_false hNotI, decide_eq_false hNot]
  | inr hLe =>
    rw [decide_eq_true ((int_ofNat_le_iff a b).mpr hLe), decide_eq_true hLe]

private theorem executes_promote (sPe aPe sRank aRank l5 : BitVec 128)
    (hS : truncateBits .i32 sPe = sPe)
    (hA : truncateBits .i32 aPe = aPe)
    (hSR : truncateBits .i32 sRank = sRank)
    (hAR : truncateBits .i32 aRank = aRank)
    (hL5 : truncateBits .i32 l5 = l5) :
    Executes Captured.body_0
      (mkState 0 0 (entryLocals Captured.body_0
        [ .scalar ⟨.i32, false, sPe⟩,
          .scalar ⟨.i32, false, aPe⟩,
          .scalar ⟨.i32, false, sRank⟩,
          .scalar ⟨.i32, false, aRank⟩,
          .scalar ⟨.i32, false, l5⟩ ] entryTail))
      (.bool (Spec.expectedPromote sPe aPe sRank aRank l5)) := by
  dsimp only [entryLocals, entryTail, Captured.body_0, List.map, List.append, liveUninitSlot]
  -- Block 0: stmt 0, 1 (storageLive 6, 7)
  apply Executes.next rfl
  apply Executes.next rfl
  -- Block 0: stmt 2 (_7 = copy _5)
  apply Executes.next
  · change (match writePlace [
        .immediate none,
        .immediate (some (.scalar ⟨.i32, false, sPe⟩)),
        .immediate (some (.scalar ⟨.i32, false, aPe⟩)),
        .immediate (some (.scalar ⟨.i32, false, sRank⟩)),
        .immediate (some (.scalar ⟨.i32, false, aRank⟩)),
        .immediate (some (.scalar ⟨.i32, false, l5⟩)),
        .immediate none, .immediate none,
        .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead]
        entryMemory 7 (.int .i32 false) (.scalar ⟨.i32, false, l5⟩) with
      | .error k => StepResult.fault k
      | .ok (ls, m) => StepResult.step ({
          frames := [{ defId := 0, blockIdx := 0, stmtIdx := 3, locals := ls }],
          callerMem := ⟨[]⟩, mem := m } : State)) = _
    unfold writePlace; rw [checkVal_i32 l5 hL5]; rfl
  -- Block 0: stmt 3 (_6 = eq _7 0)
  have hEq0 := cmp_eq_zero l5 hL5
  apply Executes.next
  · change (match (match evalBinOp .eq (.scalar ⟨.i32, false, l5⟩)
          (.scalar ⟨.i32, false, BitVec.ofNat 128 0⟩) with
        | .error k => Except.error k
        | .ok res => Except.ok (res, ([
            LocalSlot.immediate none,
            LocalSlot.immediate (some (.scalar ⟨.i32, false, sPe⟩)),
            LocalSlot.immediate (some (.scalar ⟨.i32, false, aPe⟩)),
            LocalSlot.immediate (some (.scalar ⟨.i32, false, sRank⟩)),
            LocalSlot.immediate (some (.scalar ⟨.i32, false, aRank⟩)),
            LocalSlot.immediate (some (.scalar ⟨.i32, false, l5⟩)),
            LocalSlot.immediate none, LocalSlot.immediate none,
            LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead,
            LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
      | .error k => StepResult.fault k
      | .ok (val, ls, m) =>
        match writePlace ls m 6 .bool val with
        | .error k => StepResult.fault k
        | .ok (ls', m') => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 0, stmtIdx := 4, locals := ls' }],
            callerMem := ⟨[]⟩, mem := m' } : State)) = _
    rw [hEq0]; rfl
  cases hL5Cases : decide (l5.toNat = 0) with
  | false =>
    have hNotL5 : ¬ (l5.toNat = 0) := of_decide_eq_false hL5Cases
    have hSpecFalse : Spec.expectedPromote sPe aPe sRank aRank l5 = false := by
      unfold Spec.expectedPromote; exact decide_eq_false (fun h => hNotL5 h.1)
    rw [hSpecFalse]
    apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
    apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
    apply Executes.next rfl; apply Executes.next rfl; exact Executes.ret rfl
  | true =>
    have hL5Zero : l5.toNat = 0 := of_decide_eq_true hL5Cases
    apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
    -- bb1 stmt 3 (_9 = copy _3)
    apply Executes.next
    · change (match writePlace [
          .immediate none,
          .immediate (some (.scalar ⟨.i32, false, sPe⟩)),
          .immediate (some (.scalar ⟨.i32, false, aPe⟩)),
          .immediate (some (.scalar ⟨.i32, false, sRank⟩)),
          .immediate (some (.scalar ⟨.i32, false, aRank⟩)),
          .immediate (some (.scalar ⟨.i32, false, l5⟩)),
          .immediate none, .dead, .immediate none, .immediate none,
          .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead]
          entryMemory 9 (.int .i32 false) (.scalar ⟨.i32, false, sRank⟩) with
        | .error k => StepResult.fault k
        | .ok (ls, m) => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 1, stmtIdx := 4, locals := ls }],
            callerMem := ⟨[]⟩, mem := m } : State)) = _
      unfold writePlace; rw [checkVal_i32 sRank hSR]; rfl
    apply Executes.next rfl
    -- bb1 stmt 5 (_10 = copy _4)
    apply Executes.next
    · change (match writePlace [
          .immediate none,
          .immediate (some (.scalar ⟨.i32, false, sPe⟩)),
          .immediate (some (.scalar ⟨.i32, false, aPe⟩)),
          .immediate (some (.scalar ⟨.i32, false, sRank⟩)),
          .immediate (some (.scalar ⟨.i32, false, aRank⟩)),
          .immediate (some (.scalar ⟨.i32, false, l5⟩)),
          .immediate none, .dead, .immediate none,
          .immediate (some (.scalar ⟨.i32, false, sRank⟩)), .immediate none,
          .dead, .dead, .dead, .dead, .dead, .dead, .dead, .dead]
          entryMemory 10 (.int .i32 false) (.scalar ⟨.i32, false, aRank⟩) with
        | .error k => StepResult.fault k
        | .ok (ls, m) => StepResult.step ({
            frames := [{ defId := 0, blockIdx := 1, stmtIdx := 6, locals := ls }],
            callerMem := ⟨[]⟩, mem := m } : State)) = _
      unfold writePlace; rw [checkVal_i32 aRank hAR]; rfl
    -- bb1 stmt 6 (_8 = ge _9 _10)
    have hGeR := cmp_ge_i32 sRank aRank hSR hAR
    apply Executes.next
    · change (match (match evalBinOp .ge (.scalar ⟨.i32, false, sRank⟩)
            (.scalar ⟨.i32, false, aRank⟩) with
          | .error k => Except.error k
          | .ok res => Except.ok (res, ([
              LocalSlot.immediate none,
              LocalSlot.immediate (some (.scalar ⟨.i32, false, sPe⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, aPe⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, sRank⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, aRank⟩)),
              LocalSlot.immediate (some (.scalar ⟨.i32, false, l5⟩)),
              LocalSlot.immediate none, LocalSlot.dead, LocalSlot.immediate none,
              LocalSlot.immediate none, LocalSlot.immediate none,
              LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead,
              LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
        | .error k => StepResult.fault k
        | .ok (val, ls, m) =>
          match writePlace ls m 8 .bool val with
          | .error k => StepResult.fault k
          | .ok (ls', m') => StepResult.step ({
              frames := [{ defId := 0, blockIdx := 1, stmtIdx := 7, locals := ls' }],
              callerMem := ⟨[]⟩, mem := m' } : State)) = _
      rw [hGeR]; rfl
    cases hRankCases : decide (sRank.toNat ≥ aRank.toNat) with
    | false =>
      have hNotRank : ¬ (sRank.toNat ≥ aRank.toNat) := of_decide_eq_false hRankCases
      have hSpecFalse : Spec.expectedPromote sPe aPe sRank aRank l5 = false := by
        unfold Spec.expectedPromote; exact decide_eq_false (fun h => hNotRank h.2.1)
      rw [hSpecFalse]
      apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
      apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
      apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
      exact Executes.ret rfl
    | true =>
      have hRankOk : sRank.toNat ≥ aRank.toNat := of_decide_eq_true hRankCases
      apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
      apply Executes.next rfl; apply Executes.next rfl
      -- bb2 stmt 4 (_12 = copy _2)
      apply Executes.next
      · change (match writePlace [
            .immediate none,
            .immediate (some (.scalar ⟨.i32, false, sPe⟩)),
            .immediate (some (.scalar ⟨.i32, false, aPe⟩)),
            .immediate (some (.scalar ⟨.i32, false, sRank⟩)),
            .immediate (some (.scalar ⟨.i32, false, aRank⟩)),
            .immediate (some (.scalar ⟨.i32, false, l5⟩)),
            .immediate none, .dead, .immediate none, .dead, .dead,
            .immediate none, .immediate none,
            .dead, .dead, .dead, .dead, .dead, .dead]
            entryMemory 12 (.int .i32 false) (.scalar ⟨.i32, false, aPe⟩) with
          | .error k => StepResult.fault k
          | .ok (ls, m) => StepResult.step ({
              frames := [{ defId := 0, blockIdx := 2, stmtIdx := 5, locals := ls }],
              callerMem := ⟨[]⟩, mem := m } : State)) = _
        unfold writePlace; rw [checkVal_i32 aPe hA]; rfl
      -- bb2 stmt 5 (_11 = gt _12 0)
      have hGtA := cmp_gt_zero aPe hA
      apply Executes.next
      · change (match (match evalBinOp .gt (.scalar ⟨.i32, false, aPe⟩)
              (.scalar ⟨.i32, false, BitVec.ofNat 128 0⟩) with
            | .error k => Except.error k
            | .ok res => Except.ok (res, ([
                LocalSlot.immediate none,
                LocalSlot.immediate (some (.scalar ⟨.i32, false, sPe⟩)),
                LocalSlot.immediate (some (.scalar ⟨.i32, false, aPe⟩)),
                LocalSlot.immediate (some (.scalar ⟨.i32, false, sRank⟩)),
                LocalSlot.immediate (some (.scalar ⟨.i32, false, aRank⟩)),
                LocalSlot.immediate (some (.scalar ⟨.i32, false, l5⟩)),
                LocalSlot.immediate none, LocalSlot.dead, LocalSlot.immediate none,
                LocalSlot.dead, LocalSlot.dead, LocalSlot.immediate none, LocalSlot.immediate none,
                LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
          | .error k => StepResult.fault k
          | .ok (val, ls, m) =>
            match writePlace ls m 11 .bool val with
            | .error k => StepResult.fault k
            | .ok (ls', m') => StepResult.step ({
                frames := [{ defId := 0, blockIdx := 2, stmtIdx := 6, locals := ls' }],
                callerMem := ⟨[]⟩, mem := m' } : State)) = _
        rw [hGtA]; rfl
      cases hAPeCases : decide (aPe.toNat > 0) with
      | false =>
        have hNotAPe : ¬ (aPe.toNat > 0) := of_decide_eq_false hAPeCases
        have hSpecFalse : Spec.expectedPromote sPe aPe sRank aRank l5 = false := by
          unfold Spec.expectedPromote; exact decide_eq_false (fun h => hNotAPe h.2.2.1)
        rw [hSpecFalse]
        apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
        apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
        apply Executes.next rfl; apply Executes.next rfl; exact Executes.ret rfl
      | true =>
        have hAPePos : aPe.toNat > 0 := of_decide_eq_true hAPeCases
        apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
        apply Executes.next rfl; apply Executes.next rfl
        -- bb3 stmt 4 (_15 = copy _1)
        apply Executes.next
        · change (match writePlace [
              .immediate none,
              .immediate (some (.scalar ⟨.i32, false, sPe⟩)),
              .immediate (some (.scalar ⟨.i32, false, aPe⟩)),
              .immediate (some (.scalar ⟨.i32, false, sRank⟩)),
              .immediate (some (.scalar ⟨.i32, false, aRank⟩)),
              .immediate (some (.scalar ⟨.i32, false, l5⟩)),
              .immediate none, .dead, .immediate none, .dead, .dead,
              .immediate none, .dead, .immediate none, .immediate none, .immediate none,
              .dead, .dead, .dead]
              entryMemory 15 (.int .i32 false) (.scalar ⟨.i32, false, sPe⟩) with
            | .error k => StepResult.fault k
            | .ok (ls, m) => StepResult.step ({
                frames := [{ defId := 0, blockIdx := 3, stmtIdx := 5, locals := ls }],
                callerMem := ⟨[]⟩, mem := m } : State)) = _
          unfold writePlace; rw [checkVal_i32 sPe hS]; rfl
        -- bb3 stmt 5 (_14 = cast _15 as u64)
        have hCastS := cast_i32_to_i64 sPe hS
        have hTruncS64 := trunc_i64_of_i32 sPe hS
        apply Executes.next
        · change (match (match evalIntToIntCast (.scalar ⟨.i32, false, sPe⟩) (.int .i64 false) with
              | .error k => Except.error k
              | .ok res => Except.ok (res, ([
                  LocalSlot.immediate none,
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, l5⟩)),
                  LocalSlot.immediate none, LocalSlot.dead, LocalSlot.immediate none,
                  LocalSlot.dead, LocalSlot.dead, LocalSlot.immediate none, LocalSlot.dead,
                  LocalSlot.immediate none, LocalSlot.immediate none, LocalSlot.immediate none,
                  LocalSlot.dead, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
            | .error k => StepResult.fault k
            | .ok (val, ls, m) =>
              match writePlace ls m 14 (.int .i64 false) val with
              | .error k => StepResult.fault k
              | .ok (ls', m') => StepResult.step ({
                  frames := [{ defId := 0, blockIdx := 3, stmtIdx := 6, locals := ls' }],
                  callerMem := ⟨[]⟩, mem := m' } : State)) = _
          rw [hCastS]; dsimp only; unfold writePlace; rw [checkVal_i64 sPe hTruncS64]; rfl
        apply Executes.next rfl
        -- bb3 stmt 7 (_13 = mul _14 100)
        have hMulS := mul_i64_const sPe hS 100 (by decide)
        have hS100Lt : sPe.toNat * 100 < 18446744073709551616 := by
          have h1 : sPe.toNat * 100 ≤ 4294967295 * 100 :=
            Nat.mul_le_mul_right 100 (Nat.le_of_lt_succ (toNat_lt_i32 sPe hS))
          exact Nat.lt_of_le_of_lt h1 (by decide)
        apply Executes.next
        · change (match (match evalBinOp .mul (.scalar ⟨.i64, false, sPe⟩)
                (.scalar ⟨.i64, false, BitVec.ofNat 128 100⟩) with
              | .error k => Except.error k
              | .ok res => Except.ok (res, ([
                  LocalSlot.immediate none,
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, l5⟩)),
                  LocalSlot.immediate none, LocalSlot.dead, LocalSlot.immediate none,
                  LocalSlot.dead, LocalSlot.dead, LocalSlot.immediate none, LocalSlot.dead,
                  LocalSlot.immediate none, LocalSlot.immediate none, LocalSlot.dead,
                  LocalSlot.dead, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
            | .error k => StepResult.fault k
            | .ok (val, ls, m) =>
              match writePlace ls m 13 (.int .i64 false) val with
              | .error k => StepResult.fault k
              | .ok (ls', m') => StepResult.step ({
                  frames := [{ defId := 0, blockIdx := 3, stmtIdx := 8, locals := ls' }],
                  callerMem := ⟨[]⟩, mem := m' } : State)) = _
          rw [hMulS]; dsimp only; unfold writePlace
          rw [checkVal_i64 _ (trunc_i64_of_lt _ hS100Lt)]; rfl
        apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
        -- bb3 stmt 12 (_18 = copy _2)
        apply Executes.next
        · change (match writePlace [
              .immediate none,
              .immediate (some (.scalar ⟨.i32, false, sPe⟩)),
              .immediate (some (.scalar ⟨.i32, false, aPe⟩)),
              .immediate (some (.scalar ⟨.i32, false, sRank⟩)),
              .immediate (some (.scalar ⟨.i32, false, aRank⟩)),
              .immediate (some (.scalar ⟨.i32, false, l5⟩)),
              .immediate none, .dead, .immediate none, .dead, .dead,
              .immediate none, .dead,
              .immediate (some (.scalar ⟨.i64, false, BitVec.ofNat 128 (sPe.toNat * 100)⟩)),
              .dead, .dead, .immediate none, .immediate none, .immediate none]
              entryMemory 18 (.int .i32 false) (.scalar ⟨.i32, false, aPe⟩) with
            | .error k => StepResult.fault k
            | .ok (ls, m) => StepResult.step ({
                frames := [{ defId := 0, blockIdx := 3, stmtIdx := 13, locals := ls }],
                callerMem := ⟨[]⟩, mem := m } : State)) = _
          unfold writePlace; rw [checkVal_i32 aPe hA]; rfl
        -- bb3 stmt 13 (_17 = cast _18 as u64)
        have hCastA := cast_i32_to_i64 aPe hA
        have hTruncA64 := trunc_i64_of_i32 aPe hA
        apply Executes.next
        · change (match (match evalIntToIntCast (.scalar ⟨.i32, false, aPe⟩) (.int .i64 false) with
              | .error k => Except.error k
              | .ok res => Except.ok (res, ([
                  LocalSlot.immediate none,
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, l5⟩)),
                  LocalSlot.immediate none, LocalSlot.dead, LocalSlot.immediate none,
                  LocalSlot.dead, LocalSlot.dead, LocalSlot.immediate none, LocalSlot.dead,
                  LocalSlot.immediate (some (.scalar ⟨.i64, false, BitVec.ofNat 128 (sPe.toNat * 100)⟩)),
                  LocalSlot.dead, LocalSlot.dead, LocalSlot.immediate none, LocalSlot.immediate none,
                  LocalSlot.immediate none] : List LocalSlot), entryMemory)) with
            | .error k => StepResult.fault k
            | .ok (val, ls, m) =>
              match writePlace ls m 17 (.int .i64 false) val with
              | .error k => StepResult.fault k
              | .ok (ls', m') => StepResult.step ({
                  frames := [{ defId := 0, blockIdx := 3, stmtIdx := 14, locals := ls' }],
                  callerMem := ⟨[]⟩, mem := m' } : State)) = _
          rw [hCastA]; dsimp only; unfold writePlace; rw [checkVal_i64 aPe hTruncA64]; rfl
        apply Executes.next rfl
        -- bb3 stmt 15 (_16 = mul _17 98)
        have hMulA := mul_i64_const aPe hA 98 (by decide)
        have hA98Lt : aPe.toNat * 98 < 18446744073709551616 := by
          have h1 : aPe.toNat * 98 ≤ 4294967295 * 98 :=
            Nat.mul_le_mul_right 98 (Nat.le_of_lt_succ (toNat_lt_i32 aPe hA))
          exact Nat.lt_of_le_of_lt h1 (by decide)
        apply Executes.next
        · change (match (match evalBinOp .mul (.scalar ⟨.i64, false, aPe⟩)
                (.scalar ⟨.i64, false, BitVec.ofNat 128 98⟩) with
              | .error k => Except.error k
              | .ok res => Except.ok (res, ([
                  LocalSlot.immediate none,
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, l5⟩)),
                  LocalSlot.immediate none, LocalSlot.dead, LocalSlot.immediate none,
                  LocalSlot.dead, LocalSlot.dead, LocalSlot.immediate none, LocalSlot.dead,
                  LocalSlot.immediate (some (.scalar ⟨.i64, false, BitVec.ofNat 128 (sPe.toNat * 100)⟩)),
                  LocalSlot.dead, LocalSlot.dead, LocalSlot.immediate none, LocalSlot.immediate none,
                  LocalSlot.dead] : List LocalSlot), entryMemory)) with
            | .error k => StepResult.fault k
            | .ok (val, ls, m) =>
              match writePlace ls m 16 (.int .i64 false) val with
              | .error k => StepResult.fault k
              | .ok (ls', m') => StepResult.step ({
                  frames := [{ defId := 0, blockIdx := 3, stmtIdx := 16, locals := ls' }],
                  callerMem := ⟨[]⟩, mem := m' } : State)) = _
          rw [hMulA]; dsimp only; unfold writePlace
          rw [checkVal_i64 _ (trunc_i64_of_lt _ hA98Lt)]; rfl
        apply Executes.next rfl
        -- bb3 stmt 17 (_0 = le _13 _16)
        have hCmpLe := cmp_le_i64_nat (sPe.toNat * 100) (aPe.toNat * 98) hS100Lt hA98Lt
        apply Executes.next
        · change (match (match evalBinOp .le
                (.scalar ⟨.i64, false, BitVec.ofNat 128 (sPe.toNat * 100)⟩)
                (.scalar ⟨.i64, false, BitVec.ofNat 128 (aPe.toNat * 98)⟩) with
              | .error k => Except.error k
              | .ok res => Except.ok (res, ([
                  LocalSlot.immediate none,
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aPe⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, sRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, aRank⟩)),
                  LocalSlot.immediate (some (.scalar ⟨.i32, false, l5⟩)),
                  LocalSlot.immediate none, LocalSlot.dead, LocalSlot.immediate none,
                  LocalSlot.dead, LocalSlot.dead, LocalSlot.immediate none, LocalSlot.dead,
                  LocalSlot.immediate none, LocalSlot.dead, LocalSlot.dead,
                  LocalSlot.immediate none, LocalSlot.dead, LocalSlot.dead] : List LocalSlot), entryMemory)) with
            | .error k => StepResult.fault k
            | .ok (val, ls, m) =>
              match writePlace ls m 0 .bool val with
              | .error k => StepResult.fault k
              | .ok (ls', m') => StepResult.step ({
                  frames := [{ defId := 0, blockIdx := 3, stmtIdx := 18, locals := ls' }],
                  callerMem := ⟨[]⟩, mem := m' } : State)) = _
          rw [hCmpLe]; rfl
        have hSpecEq : Spec.expectedPromote sPe aPe sRank aRank l5 =
            decide (sPe.toNat * 100 ≤ aPe.toNat * 98) := by
          unfold Spec.expectedPromote
          cases hLe : decide (sPe.toNat * 100 ≤ aPe.toNat * 98) with
          | true => exact decide_eq_true ⟨hL5Zero, hRankOk, hAPePos, of_decide_eq_true hLe⟩
          | false => exact decide_eq_false (fun h => of_decide_eq_false hLe h.2.2.2)
        rw [hSpecEq]
        apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
        apply Executes.next rfl; apply Executes.next rfl; apply Executes.next rfl
        exact Executes.ret rfl

private theorem checkArgsMatch_cons {v : Val} {vs : List Val} {ty : MirTy} {tys : List MirTy}
    (h : checkArgsMatch (v :: vs) (ty :: tys) = true) :
    checkVal v ty = true ∧ checkArgsMatch vs tys = true := by
  unfold checkArgsMatch at h
  cases hc : checkVal v ty with
  | false => rw [hc] at h; cases h
  | true => rw [hc] at h; exact ⟨rfl, h⟩

private theorem safe_body_0 (args : List Val) (hValid : ValidEntryArgs Captured.body_0 args) :
    Safe Captured.body_0 args := by
  unfold ValidEntryArgs at hValid
  dsimp only [Captured.body_0, List.drop, List.take, List.append] at hValid
  cases args with
  | nil => cases hValid
  | cons v1 args1 =>
    have ⟨hc1, hValid⟩ := checkArgsMatch_cons hValid
    cases args1 with
    | nil => cases hValid
    | cons v2 args2 =>
      have ⟨hc2, hValid⟩ := checkArgsMatch_cons hValid
      cases args2 with
      | nil => cases hValid
      | cons v3 args3 =>
        have ⟨hc3, hValid⟩ := checkArgsMatch_cons hValid
        cases args3 with
        | nil => cases hValid
        | cons v4 args4 =>
          have ⟨hc4, hValid⟩ := checkArgsMatch_cons hValid
          cases args4 with
          | nil => cases hValid
          | cons v5 args5 =>
            have ⟨hc5, hValid⟩ := checkArgsMatch_cons hValid
            cases args5 with
            | cons _ _ => cases hValid
            | nil =>
              cases checkVal_i32_elim hc1 with
              | intro sPe h1 =>
                cases h1 with
                | intro hv1 hS =>
                  subst hv1
                  cases checkVal_i32_elim hc2 with
                  | intro aPe h2 =>
                    cases h2 with
                    | intro hv2 hA =>
                      subst hv2
                      cases checkVal_i32_elim hc3 with
                      | intro sRank h3 =>
                        cases h3 with
                        | intro hv3 hSR =>
                          subst hv3
                          cases checkVal_i32_elim hc4 with
                          | intro aRank h4 =>
                            cases h4 with
                            | intro hv4 hAR =>
                              subst hv4
                              cases checkVal_i32_elim hc5 with
                              | intro l5 h5 =>
                                cases h5 with
                                | intro hv5 hL5 =>
                                  subst hv5
                                  have hV := valid_args sPe aPe sRank aRank l5 hS hA hSR hAR hL5
                                  have hLoc := initLocalsLoop_eq_entryLocals hV (by decide) entryTail_eq
                                  exact safe_of_entryLocals hLoc
                                    (executes_safe (executes_promote sPe aPe sRank aRank l5 hS hA hSR hAR hL5))

theorem totalCorrectness : Spec.shadowGateContract Captured.program := by
  intro sPe aPe sRank aRank l5 hS hA hSR hAR hL5
  have hValid := valid_args sPe aPe sRank aRank l5 hS hA hSR hAR hL5
  have hLoc := initLocalsLoop_eq_entryLocals hValid (by decide) entryTail_eq
  have hRet := returns_of_entryLocals hLoc
    (executes_returns (executes_promote sPe aPe sRank aRank l5 hS hA hSR hAR hL5))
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
      exact bodyVerified_of_safe found rfl (fun args hValid _ => safe_body_0 args hValid)
  | succ id => cases found

end Proof
