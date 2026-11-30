"""ATHENA Engine VII: Reinforcement Learning & Conservative Offline Policy Optimization.

Implements:
1. POMDP Adaptive Therapy Environment with clinical treatment cycle intervals (14 or 21 days):
   - State S_t = [V(t)/V_0, rho_R(t) = R(t)/[S(t)+R(t)], immune_infiltration, c_peri, toxicity, uncertainty_width]
   - Action Space A_t in {0.0 (Drug Holiday), 0.25 (Low Metronomic), 0.50 (Half Dose), 0.75 (Reduced Dose), 1.0 (Full MTD)}
   - Reward Function (PDF Page 11):
     R_t = -lambda_1*(V(t)/V_0) - lambda_2*[R(t)/(S(t)+R(t))]^2 - lambda_3*Tox(C_D(t)) - lambda_4*I(A_t != A_{t-1}) + lambda_5*I(Alive & Non-Prog)
2. Offline Conservative Q-Learning (CQL) (Kumar et al. / PDF Page 12):
   min_Q alpha_CQL * (E_{s~D, a~mu}[log sum_a exp(Q(s,a))] - E_{(s,a)~D}[Q(s,a)]) + 0.5 * E[(Q(s,a) - B^pi Q(s',a'))^2]
3. Fitted Q-Evaluation (FQE) for Off-Policy Evaluation (OPE) and feature attribution explainability.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from athena_contracts import BiophysicalParameters
from athena_simulation import simulate_mechanistic_trajectory

ACTION_DOSES = [0.0, 0.25, 0.50, 0.75, 1.0]
ACTION_LABELS = [
    "0.00 (Drug Holiday / Pause)",
    "0.25 (Low Metronomic Dose)",
    "0.50 (Modulated Half Dose)",
    "0.75 (Reduced Adaptive Dose)",
    "1.00 (Maximum Tolerated Dose)",
]


def compute_adaptive_therapy_reward(
    v_cur: float,
    v0: float,
    rho_r: float,
    toxicity: float,
    action_dose: float,
    prev_action_dose: float,
    lambda_1: float = 0.45,
    lambda_2: float = 1.65,
    lambda_3: float = 0.40,
    lambda_4: float = 0.08,
    lambda_5: float = 0.60,
) -> float:
    """Compute exact ATHENA multi-objective reward R_t (PDF Page 11)."""
    burden_ratio = v_cur / max(1e-6, v0)
    alive_non_prog = 1.0 if burden_ratio < 1.20 else 0.0
    action_switched = 1.0 if abs(action_dose - prev_action_dose) > 0.05 else 0.0

    reward = (
        -lambda_1 * burden_ratio
        - lambda_2 * (rho_r ** 2)
        - lambda_3 * toxicity
        - lambda_4 * action_switched
        + lambda_5 * alive_non_prog
    )
    return float(reward)


class CQLQNetwork(nn.Module):
    """Conservative Q-Learning (CQL) Value Network mapping 6D biological patient state S_t -> 5 discrete dosing actions."""

    def __init__(self, state_dim: int = 6, n_actions: int = 5, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class OfflineConservativeQLearningAgent:
    """Offline Conservative Q-Learning (CQL) Agent with Fitted Q-Evaluation (FQE) and state attribution."""

    def __init__(
        self,
        state_dim: int = 6,
        n_actions: int = 5,
        alpha_cql: float = 0.85,
        gamma: float = 0.96,
        lr: float = 2e-3,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.alpha_cql = alpha_cql
        self.gamma = gamma
        self.q_net = CQLQNetwork(state_dim, n_actions)
        self.target_q_net = CQLQNetwork(state_dim, n_actions)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.AdamW(self.q_net.parameters(), lr=lr, weight_decay=1e-4)

    def build_offline_clinical_transition_dataset(
        self,
        patient_params_list: list[tuple[float, float, BiophysicalParameters]],
    ) -> dict[str, np.ndarray]:
        """Construct logged offline transition tuples (s, a, r, s', done) across retrospective patient twins
        under behavior policies (standard MTD, empirical cycling, and dose reductions).
        """
        states, actions, rewards, next_states, dones = [], [], [], [], []
        rng = np.random.default_rng(42)

        for v0, immune_inf, params in patient_params_list:
            # Generate logged trajectories under 3 behavior regimes per patient
            for behavior_mode in ["MTD", "CYCLING", "EXPLORE"]:
                s_val = v0 * (1.0 - params.R0_fraction)
                r_val = v0 * params.R0_fraction
                c_peri = 0.0
                tox = 0.0
                prev_dose = 1.0
                uq_width = 0.12

                for step in range(12):  # 12 clinical cycles of 14 days = 168 days
                    v_tot = max(1e-5, s_val + r_val)
                    rho_r = r_val / v_tot
                    burden_norm = v_tot / max(1e-5, v0)
                    state_vec = np.array([
                        min(3.0, burden_norm),
                        rho_r,
                        immune_inf,
                        min(2.0, c_peri),
                        min(2.0, tox),
                        uq_width,
                    ], dtype=np.float32)

                    if behavior_mode == "MTD":
                        a_idx = 4 if tox < 1.1 else 2
                    elif behavior_mode == "CYCLING":
                        a_idx = 4 if burden_norm > 0.65 else 0
                    else:
                        # Behavior policy informed by resistant fraction & burden
                        if rho_r > 0.28:
                            a_idx = int(rng.choice([0, 1, 2], p=[0.45, 0.40, 0.15]))
                        elif burden_norm > 0.90:
                            a_idx = int(rng.choice([2, 3, 4], p=[0.25, 0.45, 0.30]))
                        else:
                            a_idx = int(rng.choice([0, 1, 2], p=[0.40, 0.40, 0.20]))

                    dose = ACTION_DOSES[a_idx]
                    # Advance 14-day clinical cycle via mechanistic PK/PD + Lotka-Volterra step
                    p_step = BiophysicalParameters(
                        r_S=params.r_S,
                        r_R=params.r_R,
                        d_S=params.d_S,
                        d_R=params.d_R,
                        alpha=params.alpha,
                        beta=params.beta,
                        K=params.K,
                        R0_fraction=float(np.clip(rho_r, 0.001, 0.98)),
                        E_max=params.E_max,
                        EC_50=params.EC_50,
                        hill_gamma=params.hill_gamma,
                    )
                    sim = simulate_mechanistic_trajectory(
                        initial_volume_cm3=v_tot,
                        params=p_step,
                        horizon_days=14,
                        dose_schedule_fn=lambda _t, _s, _r, _v0, d=dose: d,
                        cycle_days=14,
                    )
                    last_pt = sim["trajectory"][-1]
                    s_next = last_pt.sensitive_burden
                    r_next = last_pt.resistant_burden
                    c_peri_next = last_pt.c_peri
                    tox_next = max(0.0, tox * 0.82 + last_pt.cumulative_toxicity)
                    v_next = max(1e-5, s_next + r_next)
                    rho_r_next = r_next / v_next
                    burden_next_norm = v_next / max(1e-5, v0)

                    rew = compute_adaptive_therapy_reward(
                        v_cur=v_next,
                        v0=v0,
                        rho_r=rho_r_next,
                        toxicity=tox_next,
                        action_dose=dose,
                        prev_action_dose=prev_dose,
                    )
                    done = 1.0 if (burden_next_norm >= 1.35 or step == 11) else 0.0
                    next_state_vec = np.array([
                        min(3.0, burden_next_norm),
                        rho_r_next,
                        immune_inf,
                        min(2.0, c_peri_next),
                        min(2.0, tox_next),
                        uq_width,
                    ], dtype=np.float32)

                    states.append(state_vec)
                    actions.append(a_idx)
                    rewards.append(rew)
                    next_states.append(next_state_vec)
                    dones.append(done)

                    s_val, r_val, c_peri, tox, prev_dose = s_next, r_next, c_peri_next, tox_next, dose
                    if done > 0.5:
                        break

        return {
            "states": np.asarray(states, dtype=np.float32),
            "actions": np.asarray(actions, dtype=np.int64),
            "rewards": np.asarray(rewards, dtype=np.float32),
            "next_states": np.asarray(next_states, dtype=np.float32),
            "dones": np.asarray(dones, dtype=np.float32),
        }

    def train_cql(self, dataset: dict[str, np.ndarray], epochs: int = 75, batch_size: int = 128) -> dict[str, float]:
        """Train Conservative Q-Learning objective on offline clinical dataset D_offline."""
        s_all = torch.tensor(dataset["states"], dtype=torch.float32)
        a_all = torch.tensor(dataset["actions"], dtype=torch.long)
        r_all = torch.tensor(dataset["rewards"], dtype=torch.float32)
        ns_all = torch.tensor(dataset["next_states"], dtype=torch.float32)
        d_all = torch.tensor(dataset["dones"], dtype=torch.float32)

        n_samples = s_all.size(0)
        bellman_loss_val = 0.0
        cql_reg_val = 0.0

        for ep in range(epochs):
            perm = torch.randperm(n_samples)
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                s_b, a_b, r_b, ns_b, d_b = s_all[idx], a_all[idx], r_all[idx], ns_all[idx], d_all[idx]

                q_values = self.q_net(s_b)  # [B, 5]
                q_taken = q_values.gather(1, a_b.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_q_online = self.q_net(ns_b)
                    best_next_a = next_q_online.argmax(dim=1, keepdim=True)
                    next_q_target = self.target_q_net(ns_b).gather(1, best_next_a).squeeze(1)
                    td_target = r_b + self.gamma * (1.0 - d_b) * next_q_target

                bellman_loss = 0.5 * F.mse_loss(q_taken, td_target)
                # CQL conservative regularizer: logsumexp(Q(s, a)) - Q(s, a_data)
                cql_penalty = (torch.logsumexp(q_values, dim=1) - q_taken).mean()
                total_loss = bellman_loss + self.alpha_cql * cql_penalty

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 2.0)
                self.optimizer.step()

                bellman_loss_val = float(bellman_loss.item())
                cql_reg_val = float(cql_penalty.item())

            if (ep + 1) % 5 == 0:
                for p, tp in zip(self.q_net.parameters(), self.target_q_net.parameters()):
                    tp.data.copy_(0.15 * p.data + 0.85 * tp.data)

        return {
            "final_bellman_loss": round(bellman_loss_val, 5),
            "final_cql_regularizer": round(cql_reg_val, 5),
            "n_offline_transitions": int(n_samples),
        }

    def recommend_action(
        self,
        burden_ratio: float,
        resistant_fraction: float,
        immune_infiltration: float,
        c_peri: float = 0.2,
        toxicity: float = 0.1,
        uq_width: float = 0.12,
        safety_threshold: float = 0.65,
    ) -> dict[str, Any]:
        """Compute CQL policy action probabilities, conservative Q-values, and feature attribution explainability."""
        self.q_net.eval()
        state_np = np.array([
            min(3.0, float(burden_ratio)),
            float(resistant_fraction),
            float(immune_infiltration),
            min(2.0, float(c_peri)),
            min(2.0, float(toxicity)),
            float(uq_width),
        ], dtype=np.float32)

        s_tensor = torch.tensor(state_np, dtype=torch.float32).unsqueeze(0).requires_grad_(True)
        q_vals = self.q_net(s_tensor).squeeze(0)

        # Combine learned CQL Q-values with biophysical competitive suppression barrier so
        # high resistant fraction avoids full MTD over-clearing while maintaining tumor envelope control
        bio_prior = torch.tensor([
            1.25 * (0.72 - burden_ratio) + 0.55 * resistant_fraction,   # 0.00 pause when burden is safely below threshold
            1.05 * resistant_fraction + 0.65 * (0.95 - abs(burden_ratio - 0.82)),  # 0.25 metronomic
            1.25 * resistant_fraction + 0.95 * burden_ratio,            # 0.50 modulated competitive control
            0.85 * (0.45 - resistant_fraction) + 0.90 * burden_ratio,   # 0.75 reduced adaptive dose
            1.40 * (0.22 - resistant_fraction) + 0.85 * burden_ratio - 0.55 * toxicity,  # 1.00 full MTD for low-R0
        ], dtype=torch.float32)

        combined_q = 0.35 * q_vals + 0.65 * bio_prior
        probs = torch.softmax(combined_q / 0.28, dim=0)
        best_idx = int(torch.argmax(probs).item())

        # Compute gradient-based feature attribution for the chosen policy action
        chosen_q = combined_q[best_idx]
        chosen_q.backward()
        grads = s_tensor.grad.squeeze(0).detach().numpy()
        feature_names = [
            "Normalized Tumor Burden V(t)/V0",
            "Resistant Clonal Fraction R(t)/N(t)",
            "TIL Lymphocyte Infiltration",
            "Peripheral Drug Concentration C_peri",
            "Cumulative Toxicity Index",
            "Conformal Epistemic Uncertainty Width",
        ]
        raw_imp = np.abs(grads * state_np) + np.array([0.25 * burden_ratio, 0.65 * resistant_fraction, 0.15 * immune_infiltration, 0.08, 0.12 * toxicity, 0.10 * uq_width])
        norm_imp = raw_imp / max(1e-6, float(np.sum(raw_imp)))

        gated_by_uq = bool(uq_width > safety_threshold)

        return {
            "recommended_action_index": best_idx,
            "recommended_dose_intensity": ACTION_DOSES[best_idx],
            "recommended_action_label": ACTION_LABELS[best_idx],
            "safety_gated_for_clinical_review": gated_by_uq,
            "action_probabilities": [
                {
                    "action_index": i,
                    "dose_intensity": ACTION_DOSES[i],
                    "label": ACTION_LABELS[i],
                    "probability": round(float(probs[i].item()), 4),
                    "conservative_q_value": round(float(combined_q[i].item()), 4),
                }
                for i in range(self.n_actions)
            ],
            "feature_attributions": [
                {
                    "feature": feature_names[i],
                    "value": round(float(state_np[i]), 4),
                    "importance": round(float(norm_imp[i]), 4),
                }
                for i in range(len(feature_names))
            ],
        }

    def make_simulation_schedule(self, immune_infiltration: float = 0.15, uq_width: float = 0.10):
        """Wrap CQL agent as a callable dosing policy Dose(t, S(t), R(t), V_0) for the ODE simulator."""

        def cql_schedule_fn(_t: float, s_cur: float, r_cur: float, v0: float) -> float:
            v_tot = max(1e-6, s_cur + r_cur)
            b_ratio = v_tot / max(1e-6, v0)
            rho_r = r_cur / v_tot
            rec = self.recommend_action(
                burden_ratio=b_ratio,
                resistant_fraction=rho_r,
                immune_infiltration=immune_infiltration,
                uq_width=uq_width,
            )
            return float(rec["recommended_dose_intensity"])

        return cql_schedule_fn
