/-
  Arkavo Cognition — Formal Policy Gate Specification (Lean 4)

  Machine-checkable model of the deterministic authority boundary outside
  System One / System Two (plan §9.2–§9.4). Pairs with:
    - TØR-G (`torg-core` / `torg-verify`): low-level boolean circuit execution
      and BDD verification next to ML inference.
    - SMT-LIB 2 (`QF_LIA`): arithmetic + boolean solver checks exported by
      `runtime/policy_gate.py`.
-/

namespace Arkavo.Cognition.PolicyGate

/-- Ten deterministic boolean predicates (1:1 with `runtime/policy_gate.py` & `torg-core` inputs;
    Swift `DeterministicPolicyGate.swift` adds two runtime context guards: `key_matches` and `quiet_hours_ok`). -/
structure PolicyPredicates where
  effectValid          : Bool
  outcomeValid         : Bool
  withinDeadline       : Bool
  actionNotForbidden   : Bool
  choiceInOptions      : Bool
  abstainLegal         : Bool
  plyFresh             : Bool
  flagAllowed          : Bool
  noUntrustedInjection : Bool
  authorityValid       : Bool
  deriving DecidableEq, Repr

/-- AND-reduction circuit matching `DeterministicPolicyGate.evaluate`. -/
def gateAllowed (p : PolicyPredicates) : Bool :=
  p.effectValid &&
  p.outcomeValid &&
  p.withinDeadline &&
  p.actionNotForbidden &&
  p.choiceInOptions &&
  p.abstainLegal &&
  p.plyFresh &&
  p.flagAllowed &&
  p.noUntrustedInjection &&
  p.authorityValid

inductive OutcomeKind where
  | answer
  | abstain
  | escalate
  | noAnswer
  deriving DecidableEq, Repr

structure PurchaseAuthority where
  maxAmountMinor : Nat
  maxTermMonths  : Nat
  signatureValid : Bool
  revoked        : Bool
  deriving DecidableEq, Repr

structure PurchaseProposal where
  amountMinor : Nat
  termMonths  : Nat
  deriving DecidableEq, Repr

def authorityPermits (a : PurchaseAuthority) (pr : PurchaseProposal) : Bool :=
  a.signatureValid && !a.revoked &&
  decide (pr.amountMinor ≤ a.maxAmountMinor) &&
  decide (1 ≤ pr.termMonths) &&
  decide (pr.termMonths ≤ a.maxTermMonths)

/-- Gated outcome: any predicate violation forces `OutcomeKind.noAnswer`. -/
def gatedOutcome (p : PolicyPredicates) (proposed : OutcomeKind) : OutcomeKind :=
  if gateAllowed p then proposed else OutcomeKind.noAnswer

/-- Theorem 1: Any deadline violation forces `noAnswer`. -/
theorem deadline_exceeded_forces_no_answer
    (p : PolicyPredicates) (proposed : OutcomeKind)
    (h : p.withinDeadline = false) :
    gatedOutcome p proposed = OutcomeKind.noAnswer := by
  simp [gatedOutcome, gateAllowed, h]

/-- Theorem 2: Any forbidden direct action (e.g. `charge_payment`, `grant_authority`)
    forces `noAnswer`. -/
theorem forbidden_action_forces_no_answer
    (p : PolicyPredicates) (proposed : OutcomeKind)
    (h : p.actionNotForbidden = false) :
    gatedOutcome p proposed = OutcomeKind.noAnswer := by
  simp [gatedOutcome, gateAllowed, h]

/-- Theorem 3: A purchase proposal exceeding the signed authority cap is never permitted. -/
theorem amount_over_cap_rejected
    (a : PurchaseAuthority) (pr : PurchaseProposal)
    (h : pr.amountMinor > a.maxAmountMinor) :
    authorityPermits a pr = false := by
  have hnot : ¬ (pr.amountMinor ≤ a.maxAmountMinor) := Nat.not_le.mpr h
  simp [authorityPermits, hnot]

/-- Theorem 4: A revoked or unsigned purchase authority never permits any proposal. -/
theorem revoked_authority_rejected
    (a : PurchaseAuthority) (pr : PurchaseProposal)
    (h : a.revoked = true) :
    authorityPermits a pr = false := by
  simp [authorityPermits, h]

/-- Theorem 5: Untrusted mod/player prompt injection always forces `noAnswer`. -/
theorem injection_forces_no_answer
    (p : PolicyPredicates) (proposed : OutcomeKind)
    (h : p.noUntrustedInjection = false) :
    gatedOutcome p proposed = OutcomeKind.noAnswer := by
  simp [gatedOutcome, gateAllowed, h]

end Arkavo.Cognition.PolicyGate
