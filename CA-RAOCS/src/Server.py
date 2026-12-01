from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Union
from dataclasses import asdict, is_dataclass

import numpy as np
import torch

from .Client import Client
from .Message import Message
from .Models import FCNFashionModel, FCNCIFAR10Model, ResNet8CIFAR10Model, ResNet20CIFAR100Model
from .PhysicalSystem import PhysicalSystem


class Server:
    """
    Central server coordinating the federated learning process.

    The server:
      - optimizes selection from cached norms and readiness-adjusted costs;
      - decides conditional uploading after sampling;
      - requests local preparation only from clients lacking a full cached update;
      - requests full uploads and aggregation only when the threshold is reached;
      - retains prepared updates and skips redundant evaluation on failed rounds;
      - records attempted rounds, modeled energy, communication and RB usage.
    """

    def __init__(
        self,
        clients: Sequence[Client],
        model: Union[FCNFashionModel, FCNCIFAR10Model, ResNet8CIFAR10Model, ResNet20CIFAR100Model],
        num_rounds: int,
        learning_rate: float,
        local_epochs: int,
        results_dir: str | Path = "results",
        run_name: str = "simulation",
        server_id: str = "server",
        config: object | None = None,
        physical_system: PhysicalSystem | None = None,
    ) -> None:
        self.clients = list(clients)
        self.global_model = model
        self.num_rounds = num_rounds
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.server_id = server_id
        self.run_name = run_name

        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.config = asdict(config) if is_dataclass(config) else config
        self.communication_budget = (
            None if self.config is None else self.config.get("communication_budget")
        )

        self.used_communication_bytes = 0
        self.completed_rounds = 0

        self.physical_system = physical_system
        self.current_physical_state = None

        self.round_deadline_seconds = (
            10.0
            if self.config is None
            else float(self.config.get("round_deadline_seconds", 10.0))
        )

        self.resource_block_budget = (
            len(self.clients)
            if self.config is None
            else int(self.config.get("resource_block_budget", len(self.clients)))
        )

        self.p_min = (
            0.1
            if self.config is None
            else float(self.config.get("p_min", 0.1))
        )

        self.probe_update_norm_initialization = (
            True
            if self.config is None
            else bool(self.config.get("probe_update_norm_initialization", True))
        )

        self.refresh_probability = (
            0.0
            if self.config is None
            else float(self.config.get("refresh_probability", 0.0))
        )

        if not (0.0 <= self.refresh_probability <= 1.0):
            raise ValueError("refresh_probability must be in [0, 1].")

        seed = (
            None if self.config is None else self.config.get("seed", None)
        )

        self.sampling_rng = np.random.default_rng(seed)
        self.refresh_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 1]) if seed is not None else None)

        # Client data weights alpha_k = n_k / n
        self.client_num_examples = np.array(
            [client.num_train_examples() for client in self.clients],
            dtype=float,
        )
        self.client_weights = self.client_num_examples / np.sum(self.client_num_examples)

        model_parameters = self.global_model.get_model_parameters()

        num_model_parameters = sum(param.size for param in model_parameters)
        initial_update_norm = np.sqrt(float(num_model_parameters))

        self.model_update_size_bits = int(
            8 * sum(param.nbytes for param in model_parameters)
        )

        self.estimated_update_norms = np.full(
            len(self.clients),
            initial_update_norm,
            dtype=float,
        )

        self.computation_times_seconds = np.asarray(
            getattr(physical_system, "computation_times_seconds", np.zeros(len(self.clients))),
            dtype=float,
        )
        if self.computation_times_seconds.shape != (len(self.clients),):
            raise ValueError("Computation time array must have one entry per client.")
        self.cumulative_energy_joules = 0.0
        self.successful_aggregations = 0
        self.aggregation_threshold_ratio = (
            0.1 if self.config is None
            else float(self.config.get("aggregation_threshold_ratio", 0.1))
        )
        if not (0.0 < self.aggregation_threshold_ratio <= 1.0):
            raise ValueError("aggregation_threshold_ratio must be in (0,1]")
        self.min_aggregation_clients = math.ceil(self.aggregation_threshold_ratio * len(self.clients))
        self.readiness = np.zeros(len(self.clients), dtype=bool)
        self.model_version = 0
        self.last_eval_loss: float | None = None
        self.last_eval_acc: float | None = None
        self.history: List[dict] = []

    def get_computation_times(self) -> np.ndarray:
        """Fixed heterogeneous client computation times, in seconds."""
        if self.current_physical_state is not None and "computation_times_seconds" in self.current_physical_state:
            return np.asarray(self.current_physical_state["computation_times_seconds"], dtype=float)
        return self.computation_times_seconds

    def compute_minimum_required_resource_blocks(self) -> np.ndarray:
        """Ready clients upload in tau; unready clients use tau-Tcomp."""
        required = np.full(len(self.clients), np.inf, dtype=float)
        if self.current_physical_state is None:
            return required
        rates = np.asarray(self.current_physical_state["communication_rates_bps"], dtype=float)
        times = self.get_computation_times()
        # Permanent training eligibility is based on fixed Tcomp, not readiness.
        trainable = np.isfinite(times) & (times >= 0) & (times < self.round_deadline_seconds)
        window = self.round_deadline_seconds - np.where(self.readiness, 0.0, times)
        eligible = trainable & np.isfinite(rates) & (rates > 0) & (window > 0)
        required[eligible] = np.maximum(
            self.model_update_size_bits / (rates[eligible] * window[eligible]), 1e-12
        )
        required[required > self.resource_block_budget] = np.inf
        return required

    def compute_energy_probability_caps(self, minimum_required_blocks: np.ndarray) -> dict:
        """Readiness-dependent expected per-round energy caps.

        L=download+computation, V=upload, D=prepared flag:
        p[(1-D)L+V] + (1-p)(1-D)qL <= E.
        These are EXPECTED energy caps, not cumulative battery constraints.
        """
        n = len(self.clients)
        raw = np.zeros(n, dtype=float)
        caps = np.zeros(n, dtype=float)
        if self.current_physical_state is None:
            return dict(raw_energy_probability_caps=raw, final_energy_probability_caps=caps,
                        energy_feasible_mask=np.zeros(n,dtype=bool),
                        removed_by_energy_mask=np.zeros(n,dtype=bool),
                        num_clients_removed_by_energy=0, num_clients_with_cap_below_pmin=0)
        state=self.current_physical_state
        E=np.asarray(state["energy_budget_joules"],dtype=float)
        L=np.asarray(state["download_energy_joules"],dtype=float)+np.asarray(state["computation_energy_joules"],dtype=float)
        V=np.asarray(state["upload_energy_joules"],dtype=float)
        not_ready=(~self.readiness).astype(float)
        numerator=E-not_ready*self.refresh_probability*L
        denominator=not_ready*(1-self.refresh_probability)*L+V
        feasible_rb=np.isfinite(minimum_required_blocks)&(minimum_required_blocks>0)
        valid=feasible_rb & np.isfinite(numerator) & (numerator>0) & np.isfinite(denominator)&(denominator>0)
        raw[valid]=numerator[valid]/denominator[valid]
        caps[valid]=np.minimum(1.0,raw[valid])
        feasible=valid&(caps>0)
        removed=feasible_rb & (~feasible)
        return dict(raw_energy_probability_caps=raw,final_energy_probability_caps=caps,
                    energy_feasible_mask=feasible,removed_by_energy_mask=removed,
                    num_clients_removed_by_energy=int(np.sum(removed)),
                    num_clients_with_cap_below_pmin=int(np.sum(feasible & (caps < self.p_min))))

    def compute_reaocs_probabilities(
            self,
            minimum_required_blocks: np.ndarray,
            probability_caps: np.ndarray,
    ) -> np.ndarray:
        """
        Compute REAOCS probabilities using capped water-filling.

        Objective constraint:
            sum_k p_k b_{k,min} <= B

        Energy cap:
            0 < p_k <= bar_p_k

        Difference from RAOCS:
            saturation is at bar_p_k instead of 1.
        """
        num_clients = len(self.clients)
        probabilities = np.zeros(num_clients, dtype=float)

        probability_caps = np.asarray(probability_caps, dtype=float)

        # Make sure the cap used in the formulation is:
        #   bar_p_k = min(1, max(0, hat_p_k))
        probability_caps = np.where(
            np.isfinite(probability_caps),
            np.minimum(1.0, np.maximum(0.0, probability_caps)),
            0.0,
        )

        finite_clients = (
                np.isfinite(minimum_required_blocks)
                & (minimum_required_blocks > 0.0)
                & np.isfinite(probability_caps)
                & (probability_caps > 0.0)
        )

        if not np.any(finite_clients):
            return probabilities

        scores = self.client_weights * self.estimated_update_norms
        scores = np.maximum(scores, 1e-12)

        remaining = finite_clients.copy()
        remaining_budget = float(self.resource_block_budget)

        while True:
            remaining_indices = np.where(remaining)[0]

            if len(remaining_indices) == 0 or remaining_budget <= 0.0:
                break

            b_remaining = minimum_required_blocks[remaining_indices]
            scores_remaining = scores[remaining_indices]

            denominator = np.sum(scores_remaining * np.sqrt(b_remaining))

            if denominator <= 0.0:
                break

            scale = remaining_budget / denominator

            candidate_probabilities = (
                    scale * scores_remaining / np.sqrt(b_remaining)
            )

            candidate_caps = probability_caps[remaining_indices]

            saturated_mask = candidate_probabilities >= candidate_caps

            if not np.any(saturated_mask):
                probabilities[remaining_indices] = candidate_probabilities
                break

            saturated_indices = remaining_indices[saturated_mask]
            saturated_caps = probability_caps[saturated_indices]

            probabilities[saturated_indices] = saturated_caps
            remaining[saturated_indices] = False

            # Saturated clients consume cap_k * b_{k,min}, not b_{k,min}.
            remaining_budget -= float(
                np.sum(saturated_caps * minimum_required_blocks[saturated_indices])
            )

        probabilities = np.minimum(probabilities, probability_caps)
        probabilities = np.clip(probabilities, 0.0, 1.0)

        return probabilities


    def sample_clients_from_probabilities(self, probabilities: np.ndarray) -> List[Client]:
        """Independent Bernoulli sampling; NO nonempty-set fallback."""
        if len(probabilities) == 0 or float(np.sum(probabilities)) <= 0:
            return []
        indices=np.where(self.sampling_rng.random(len(probabilities)) < probabilities)[0]
        return [self.clients[int(i)] for i in indices]

    def compute_actual_energy_consumed(self, prepared_client_ids: list[int],
                                       uploaded_client_ids: list[int]) -> np.ndarray:
        """Charge L for new preparations; V for actual full uploads; norms are free."""
        actual=np.zeros(len(self.clients),dtype=float)
        if self.current_physical_state is None:
            return actual
        state=self.current_physical_state
        L=np.asarray(state["download_energy_joules"],dtype=float)+np.asarray(state["computation_energy_joules"],dtype=float)
        V=np.asarray(state["upload_energy_joules"],dtype=float)
        actual[prepared_client_ids]+=L[prepared_client_ids]
        actual[uploaded_client_ids]+=V[uploaded_client_ids]
        return actual

    @staticmethod
    def compute_update_norm(
        global_parameters: list[np.ndarray],
        local_parameters: list[np.ndarray],
    ) -> float:
        """
        Compute ||local_parameters - global_parameters||_2.
        """
        squared_norm = 0.0

        for global_param, local_param in zip(global_parameters, local_parameters):
            diff = local_param - global_param
            squared_norm += float(np.sum(diff * diff))

        return float(np.sqrt(squared_norm))

    def set_observed_update_norms(
            self,
            observed_update_norms: dict[int, float],
    ) -> None:
        """
        Store observed update norms.
        """
        for client_id, update_norm in observed_update_norms.items():
            client_id = int(client_id)
            safe_norm = max(float(update_norm), 0.0)

            self.estimated_update_norms[client_id] = safe_norm

    def reaocs_aggregate_updates(
            self,
            global_parameters: list[np.ndarray],
            client_parameters: list[list[np.ndarray]],
            selected_client_ids: list[int],
            sampling_probabilities: np.ndarray,
    ) -> list[np.ndarray]:
        """
        Aggregate selected client updates using inverse-probability weighting.

        Delta = sum_{k in A_t} (alpha_k / max(p_k, p_min)) Delta_k
        w_next = w_current + Delta

        Here p_min is only an aggregation-stability floor. It does not change
        the true sampling probability and does not affect energy feasibility.
        """
        aggregated_update = [
            np.zeros_like(param) for param in global_parameters
        ]

        for local_params, client_id in zip(client_parameters, selected_client_ids):
            alpha_k = self.client_weights[client_id]
            p_k = max(float(sampling_probabilities[client_id]), self.p_min)

            for layer_idx, (global_param, local_param) in enumerate(
                    zip(global_parameters, local_params)
            ):
                client_update = local_param - global_param
                aggregated_update[layer_idx] += (alpha_k / p_k) * client_update

        new_global_parameters = [
            global_param + update
            for global_param, update in zip(global_parameters, aggregated_update)
        ]

        return new_global_parameters

    @staticmethod
    def weighted_average(values: List[float], weights: List[int]) -> float:
        """
        Compute a weighted average.
        """
        if not values or not weights or sum(weights) == 0:
            return 0.0
        return float(sum(v * w for v, w in zip(values, weights)) / sum(weights))

    def _query_update_norms(
            self,
            round_id: int,
            client_ids: Sequence[int],
            global_parameters: list[np.ndarray],
    ) -> dict[int, float]:
        """
        Ask the given clients to train locally and return only update norms.
        """
        update_norms: dict[int, float] = {}

        for client_id in client_ids:
            client_id = int(client_id)
            client = self.clients[client_id]

            message = Message(
                sender_id=self.server_id,
                receiver_id=f"client_{client.client_id}",
                message_type="query_update_norm",
                round_id=round_id,
                parameters=global_parameters,
                metrics={},
                config={
                    "lr": self.learning_rate,
                    "local_epochs": self.local_epochs,
                },
            )

            reply = client.handle_message(message)
            update_norms[client_id] = float(reply.metrics["update_norm"])

        return update_norms

    def _send_evaluate_messages(self, round_id: int) -> List[Message]:
        """
        Send the current global model to all clients for local evaluation.
        """
        replies: List[Message] = []

        global_parameters = self.global_model.get_model_parameters()

        for client in self.clients:
            message = Message(
                sender_id=self.server_id,
                receiver_id=f"client_{client.client_id}",
                message_type="evaluate",
                round_id=round_id,
                parameters=global_parameters,
                metrics={},
                config={},
            )
            reply = client.handle_message(message)
            replies.append(reply)

        return replies

    def _save_history(self) -> None:
        """
        Save simulation configuration and round-by-round metrics as JSON.
        """
        history_path = self.results_dir / f"{self.run_name}.json"

        final_config = dict(self.config) if self.config is not None else {}

        final_config["num_server_rounds"] = int(self.completed_rounds)
        final_config["communication_budget"] = int(self.used_communication_bytes)

        output = {
            "config": final_config,
            "metrics": self.history,
        }

        history_path.write_text(json.dumps(output, indent=2))

    def _save_final_model(self) -> None:
        """
        Save the final global model as a PyTorch checkpoint.
        """
        model_path = self.results_dir / f"{self.run_name}_final_model.pt"
        torch.save(self.global_model.state_dict(), model_path)

    def initialize_update_norms_with_probe(self) -> None:
        """
        Perform a fake/probe round before round 1 to initialize all update norms.

        No full model updates are uploaded or aggregated.
        """
        global_parameters = self.global_model.get_model_parameters()
        all_client_ids = list(range(len(self.clients)))

        probe_update_norms = self._query_update_norms(
            round_id=0,
            client_ids=all_client_ids,
            global_parameters=global_parameters,
        )

        self.set_observed_update_norms(
            observed_update_norms=probe_update_norms,
        )

    def _prepare_client(self, client_id: int, round_id: int,
                        global_parameters: list[np.ndarray]) -> Message:
        client=self.clients[client_id]
        return client.handle_message(Message(
            sender_id=self.server_id,receiver_id=f"client_{client_id}",
            message_type="prepare_update",round_id=round_id,
            parameters=global_parameters,
            config={"lr":self.learning_rate,"local_epochs":self.local_epochs,
                    "model_version":self.model_version},
        ))

    def _upload_client(self, client_id: int, round_id: int) -> Message:
        return self.clients[client_id].handle_message(Message(
            sender_id=self.server_id,receiver_id=f"client_{client_id}",
            message_type="get_prepared_update",round_id=round_id,
            parameters=None, config={"model_version":self.model_version},
        ))

    def _initial_evaluation(self) -> None:
        """Evaluate initial w0 once; reuse the value on skipped uploading rounds."""
        replies=self._send_evaluate_messages(round_id=0)
        weights=[int(r.metrics["num_examples"]) for r in replies]
        self.last_eval_loss=self.weighted_average([float(r.metrics.get("eval_loss",0.)) for r in replies],weights)
        self.last_eval_acc=self.weighted_average([float(r.metrics.get("eval_acc",0.)) for r in replies],weights)

    def _refresh_candidates(self, selected_set: set[int]) -> list[int]:
        """Refresh only unready, unselected, permanently trainable, energy-feasible clients."""
        if self.refresh_probability<=0:
            return []
        state=self.current_physical_state
        E=np.asarray(state["energy_budget_joules"],dtype=float)
        L=np.asarray(state["download_energy_joules"],dtype=float)+np.asarray(state["computation_energy_joules"],dtype=float)
        times=self.get_computation_times()
        # At equality qL=E we conservatively forbid refreshing, as agreed.
        eligible=[i for i in range(len(self.clients))
                  if i not in selected_set and not self.readiness[i]
                  and 0<=times[i]<self.round_deadline_seconds
                  and self.refresh_probability*L[i]<E[i]]
        if self.refresh_probability==1:
            return eligible
        draws=self.refresh_rng.random(len(eligible))
        return [i for i,draw in zip(eligible,draws) if draw<self.refresh_probability]

    def run(self) -> List[dict]:
        """FL rounds: select, decide J, prepare/refresh, optionally upload/aggregate."""
        if self.probe_update_norm_initialization:
            self.initialize_update_norms_with_probe()
        self._initial_evaluation()

        for round_id in range(1,self.num_rounds+1):
            if self.communication_budget is not None and self.used_communication_bytes>=self.communication_budget:
                break
            if self.physical_system is not None:
                self.current_physical_state=self.physical_system(return_details=False)
            if self.current_physical_state is None:
                raise ValueError("CA-REAOCS requires physical-system state")
            # The complete cached norm vector is available before probabilities are calculated.
            norms_before=self.estimated_update_norms.copy()
            readiness_before=self.readiness.copy()
            bmin=self.compute_minimum_required_resource_blocks()
            cap_info=self.compute_energy_probability_caps(bmin)
            caps=cap_info["final_energy_probability_caps"]
            probabilities=self.compute_reaocs_probabilities(bmin,caps)
            selected_clients=self.sample_clients_from_probabilities(probabilities)
            selected_ids=[int(c.client_id) for c in selected_clients]
            selected_set=set(selected_ids)
            success=len(selected_ids)>=self.min_aggregation_clients
            w_before=self.global_model.get_model_parameters()

            # Preparation costs computation/download exactly once per global version.
            prepared_ids=[]
            refreshed_ids=[]
            train_loss={}
            train_acc={}
            download_bytes={}
            upload_bytes={}
            for cid in selected_ids:
                if not self.readiness[cid]:
                    reply=self._prepare_client(cid,round_id,w_before)
                    prepared_ids.append(cid)
                    self.readiness[cid]=True
                    self.estimated_update_norms[cid]=float(reply.metrics["update_norm"])
                    download_bytes[f"client_{cid}"]=int(reply.metrics["download_bytes"])
                    train_loss[f"client_{cid}"]=float(reply.metrics.get("train_loss",0.))
                    train_acc[f"client_{cid}"]=float(reply.metrics.get("train_acc",0.))

            refreshed_ids=self._refresh_candidates(selected_set)
            for cid in refreshed_ids:
                reply=self._prepare_client(cid,round_id,w_before)
                prepared_ids.append(cid)
                self.readiness[cid]=True
                self.estimated_update_norms[cid]=float(reply.metrics["update_norm"])
                download_bytes[f"client_{cid}"]=int(reply.metrics["download_bytes"])
                train_loss[f"client_{cid}"]=float(reply.metrics.get("train_loss",0.))
                train_acc[f"client_{cid}"]=float(reply.metrics.get("train_acc",0.))

            if success:
                local_parameters=[]
                for cid in selected_ids:
                    reply=self._upload_client(cid,round_id)
                    local_parameters.append(reply.parameters)
                    upload_bytes[f"client_{cid}"]=int(reply.metrics["upload_bytes"])
                w_next=self.reaocs_aggregate_updates(
                    global_parameters=w_before,client_parameters=local_parameters,
                    selected_client_ids=selected_ids,sampling_probabilities=probabilities)
                self.global_model.set_model_parameters(w_next)
                self.successful_aggregations+=1
                self.model_version+=1
                for client in self.clients:
                    client.invalidate_prepared_update()
                self.readiness[:]=False
                evaluation=self._send_evaluate_messages(round_id=round_id)
                counts=[int(x.metrics["num_examples"]) for x in evaluation]
                self.last_eval_loss=self.weighted_average([float(x.metrics.get("eval_loss",0)) for x in evaluation],counts)
                self.last_eval_acc=self.weighted_average([float(x.metrics.get("eval_acc",0)) for x in evaluation],counts)

            # If J=0 the model and evaluation are unchanged, but every round has a metrics row.
            round_bytes=sum(download_bytes.values())+sum(upload_bytes.values())
            self.used_communication_bytes+=round_bytes
            self.completed_rounds=round_id
            actual_energy=self.compute_actual_energy_consumed(
                prepared_client_ids=prepared_ids,
                uploaded_client_ids=selected_ids if success else [])
            round_energy=float(np.sum(actual_energy))
            self.cumulative_energy_joules+=round_energy
            prospective_rb=float(np.sum(bmin[selected_ids])) if selected_ids else 0.0
            used_rb=prospective_rb if success else 0.0
            row={
                "round":round_id,"round_aggregated":bool(success),
                "cumulative_aggregations":int(self.successful_aggregations),
                "model_version":int(self.model_version),
                "aggregation_threshold_clients":int(self.min_aggregation_clients),
                "elapsed_time_seconds":round_id*self.round_deadline_seconds,
                "selected_clients":selected_ids,
                "uploaded_clients":selected_ids if success else [],
                "newly_prepared_clients":prepared_ids,
                "refreshed_clients":refreshed_ids,
                "ready_clients_before_sampling":np.where(readiness_before)[0].tolist(),
                "ready_clients_after_round":np.where(self.readiness)[0].tolist(),
                "sampling_probabilities":probabilities.tolist(),
                "energy_probability_caps":caps.tolist(),
                "estimated_update_norms_before_sampling":norms_before.tolist(),
                "estimated_update_norms_after_round":self.estimated_update_norms.tolist(),
                "computation_times_seconds":self.get_computation_times().tolist(),
                "minimum_required_resource_blocks":[float(x) if np.isfinite(x) else None for x in bmin],
                "round_resource_block_budget":float(self.resource_block_budget),
                "assigned_resource_blocks":{f"client_{i}":float(bmin[i]) for i in selected_ids} if success else {},
                "prospective_selected_resource_blocks":prospective_rb,
                "used_resource_blocks":used_rb,
                "selected_resource_blocks":used_rb,
                "rb_budget_violated":bool(success and used_rb>self.resource_block_budget+1e-9),
                "actual_energy_consumed_joules":actual_energy.tolist(),
                "round_energy_joules":round_energy,
                "cumulative_energy_joules":self.cumulative_energy_joules,
                "upload_bytes":upload_bytes,
                "download_bytes":download_bytes,
                "round_communication_bytes":int(round_bytes),
                "cumulative_communication_bytes":int(self.used_communication_bytes),
                "uplink_rates_per_resource_block_bps":np.asarray(self.current_physical_state["communication_rates_bps"]).tolist(),
                "train_loss":train_loss,"train_acc":train_acc,
                "fed_eval_loss":self.last_eval_loss,
                "fed_eval_acc":self.last_eval_acc,
            }
            self.history.append(row)
            print(row, flush=True)

        self._save_history()
        self._save_final_model()
        return self.history
