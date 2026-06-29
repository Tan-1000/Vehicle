import numpy as np


class MobilitySimulator:
    """
    Vehicle mobility engine for SAGIN-MEC-CF-mMIMO.

    Vehicles use a Gauss-Markov mobility model for realistic movement.
    """

    def __init__(
        self,
        area_length_m,
        area_width_m,
        num_vehicles,
        uav_positions,
        highway_mode=False,
        gauss_markov_alpha=0.92,
        vehicle_speed_noise_std_mps=2.0,
        min_vehicle_speed_mps=8.0,
        max_vehicle_speed_mps=35.0,
        mean_vehicle_speed_mps=22.0,
        boundary_mode="reflect",
        initial_vehicle_positions=None,
        initial_vehicle_velocities=None,
        preferred_vehicle_velocities=None,
        rng_seed=None,
    ):
        self.area_length_m = float(area_length_m)
        self.area_width_m = float(area_width_m)
        self.num_vehicles = int(num_vehicles)
        self.gauss_markov_alpha = float(gauss_markov_alpha)
        self.vehicle_speed_noise_std_mps = float(vehicle_speed_noise_std_mps)
        self.min_vehicle_speed_mps = float(min_vehicle_speed_mps)
        self.max_vehicle_speed_mps = float(max_vehicle_speed_mps)
        self.mean_vehicle_speed_mps = float(mean_vehicle_speed_mps)
        self.boundary_mode = str(boundary_mode).lower()
        self.rng = np.random.default_rng(rng_seed)
        self.highway_mode = bool(highway_mode)

        if self.highway_mode:
            self.boundary_mode = "wrap"
            if self.area_width_m < 6.0:
                raise ValueError("highway mode requires area_width_m >= 6 for two lanes.")

        if self.area_length_m <= 0.0 or self.area_width_m <= 0.0:
            raise ValueError("Ground area dimensions must be strictly positive.")
        if self.num_vehicles <= 0:
            raise ValueError("num_vehicles must be a positive integer.")
        if not (0.0 <= self.gauss_markov_alpha < 1.0):
            raise ValueError("gauss_markov_alpha must satisfy 0 <= alpha < 1.")
        if self.min_vehicle_speed_mps < 0.0 or self.max_vehicle_speed_mps <= 0.0:
            raise ValueError("Vehicle speed bounds must be non-negative and non-zero.")
        if self.min_vehicle_speed_mps > self.max_vehicle_speed_mps:
            raise ValueError("min_vehicle_speed_mps cannot exceed max_vehicle_speed_mps.")
        if self.boundary_mode not in {"reflect", "wrap"}:
            raise ValueError("boundary_mode must be either 'reflect' or 'wrap'.")

        self.area_center_xy = np.array(
            [0.5 * self.area_length_m, 0.5 * self.area_width_m],
            dtype=float,
        )

        self.uav_ids, self.uav_position_matrix = self._normalize_node_positions(
            uav_positions,
            expected_dimension=3,
            default_prefix="uav",
        )
        self.num_uavs = len(self.uav_ids)

        self.vehicle_ids = np.array(
            [f"vehicle_{index}" for index in range(self.num_vehicles)],
            dtype=object,
        )
        self.vehicle_positions_xy = self._initialize_vehicle_positions(initial_vehicle_positions)
        self.preferred_vehicle_velocities_xy = self._initialize_preferred_vehicle_velocities(
            preferred_vehicle_velocities
        )
        self.vehicle_velocities_xy = self._initialize_vehicle_velocities(initial_vehicle_velocities)

    @staticmethod
    def _normalize_node_positions(node_positions, expected_dimension, default_prefix):
        if isinstance(node_positions, dict):
            node_ids = list(node_positions.keys())
            matrix = np.asarray([node_positions[node_id] for node_id in node_ids], dtype=float)
        else:
            matrix = np.asarray(node_positions, dtype=float)
            if matrix.ndim == 1:
                matrix = matrix.reshape(1, -1)
            node_ids = [f"{default_prefix}_{index}" for index in range(matrix.shape[0])]

        if matrix.ndim != 2 or matrix.shape[1] != expected_dimension:
            raise ValueError(
                f"{default_prefix} positions must have shape (N, {expected_dimension})."
            )
        return node_ids, matrix

    def _initialize_vehicle_positions(self, initial_vehicle_positions):
        if initial_vehicle_positions is None:
            if self.highway_mode:
                half = self.num_vehicles // 2
                lane_centers = np.array(
                    [self.area_width_m * 0.25, self.area_width_m * 0.75]
                )
                y_pos = np.concatenate([
                    np.full(half, lane_centers[0]),
                    np.full(self.num_vehicles - half, lane_centers[1]),
                ])
                positions_xy = np.column_stack(
                    (
                        self.rng.uniform(0.0, self.area_length_m, size=self.num_vehicles),
                        y_pos,
                    )
                )
            else:
                positions_xy = np.column_stack(
                    (
                        self.rng.uniform(0.0, self.area_length_m, size=self.num_vehicles),
                        self.rng.uniform(0.0, self.area_width_m, size=self.num_vehicles),
                    )
                )
        else:
            positions_xy = np.asarray(initial_vehicle_positions, dtype=float)
            if positions_xy.ndim != 2 or positions_xy.shape != (self.num_vehicles, 2):
                raise ValueError(
                    "initial_vehicle_positions must have shape (num_vehicles, 2)."
                )

        positions_xy[:, 0] = np.clip(positions_xy[:, 0], 0.0, self.area_length_m)
        positions_xy[:, 1] = np.clip(positions_xy[:, 1], 0.0, self.area_width_m)
        return positions_xy

    def _initialize_preferred_vehicle_velocities(self, preferred_vehicle_velocities):
        if preferred_vehicle_velocities is not None:
            preferred = np.asarray(preferred_vehicle_velocities, dtype=float)
            if preferred.ndim != 2 or preferred.shape != (self.num_vehicles, 2):
                raise ValueError(
                    "preferred_vehicle_velocities must have shape (num_vehicles, 2)."
                )
            return preferred

        if self.highway_mode:
            half = self.num_vehicles // 2
            lane_directions = np.concatenate([
                np.ones(half),
                np.full(self.num_vehicles - half, -1.0),
            ])
            preferred = np.column_stack(
                (
                    lane_directions * self.mean_vehicle_speed_mps,
                    np.zeros(self.num_vehicles),
                )
            )
        else:
            lane_directions = self.rng.choice(np.array([1.0, -1.0]), size=self.num_vehicles)
            lateral_perturbation = self.rng.normal(loc=0.0, scale=0.05, size=self.num_vehicles)
            preferred = np.column_stack(
                (
                    lane_directions * self.mean_vehicle_speed_mps,
                    lateral_perturbation * self.mean_vehicle_speed_mps,
                )
            )
        return preferred

    def _initialize_vehicle_velocities(self, initial_vehicle_velocities):
        if initial_vehicle_velocities is not None:
            velocities = np.asarray(initial_vehicle_velocities, dtype=float)
            if velocities.ndim != 2 or velocities.shape != (self.num_vehicles, 2):
                raise ValueError(
                    "initial_vehicle_velocities must have shape (num_vehicles, 2)."
                )
        else:
            velocities = self.preferred_vehicle_velocities_xy + self.rng.normal(
                loc=0.0,
                scale=0.5 * self.vehicle_speed_noise_std_mps,
                size=(self.num_vehicles, 2),
            )

        return self._clip_velocity_norms(velocities)

    def _clip_velocity_norms(self, velocity_matrix):
        velocity_matrix = np.asarray(velocity_matrix, dtype=float)
        speeds = np.linalg.norm(velocity_matrix, axis=1, keepdims=True)

        low_speed_mask = speeds[:, 0] < 1e-12
        if np.any(low_speed_mask):
            fallback_direction = self.preferred_vehicle_velocities_xy[low_speed_mask]
            fallback_norm = np.linalg.norm(fallback_direction, axis=1, keepdims=True)
            fallback_direction = fallback_direction / np.maximum(fallback_norm, 1e-12)
            velocity_matrix[low_speed_mask] = fallback_direction * self.min_vehicle_speed_mps
            speeds = np.linalg.norm(velocity_matrix, axis=1, keepdims=True)

        clipped_speeds = np.clip(speeds, self.min_vehicle_speed_mps, self.max_vehicle_speed_mps)
        scaling = clipped_speeds / np.maximum(speeds, 1e-12)
        return velocity_matrix * scaling

    @staticmethod
    def _reflect_coordinate(position_component, velocity_component, boundary_length):
        wrapped = np.mod(position_component, 2.0 * boundary_length)
        reflected_mask = wrapped > boundary_length
        reflected_position = np.where(reflected_mask, 2.0 * boundary_length - wrapped, wrapped)
        reflected_velocity = np.where(reflected_mask, -velocity_component, velocity_component)
        return reflected_position, reflected_velocity

    def get_vehicle_positions(self):
        positions_xyz = np.column_stack(
            (self.vehicle_positions_xy, np.zeros(self.num_vehicles, dtype=float))
        )
        return {
            vehicle_id: positions_xyz[index].copy()
            for index, vehicle_id in enumerate(self.vehicle_ids)
        }

    def get_vehicle_velocity_vectors(self):
        velocity_xyz = np.column_stack(
            (self.vehicle_velocities_xy, np.zeros(self.num_vehicles, dtype=float))
        )
        return {
            vehicle_id: velocity_xyz[index].copy()
            for index, vehicle_id in enumerate(self.vehicle_ids)
        }

    def get_uav_positions(self):
        return {
            uav_id: self.uav_position_matrix[index].copy()
            for index, uav_id in enumerate(self.uav_ids)
        }

    def update_vehicle_states(self, dt):
        dt = float(dt)
        if dt <= 0.0:
            raise ValueError("dt must be strictly positive.")

        alpha = self.gauss_markov_alpha
        noise = (
            np.sqrt(1.0 - alpha ** 2)
            * self.vehicle_speed_noise_std_mps
            * self.rng.standard_normal((self.num_vehicles, 2))
        )

        if self.highway_mode:
            noise[:, 1] = 0.0

        updated_velocities = (
            alpha * self.vehicle_velocities_xy
            + (1.0 - alpha) * self.preferred_vehicle_velocities_xy
            + noise
        )
        updated_velocities = self._clip_velocity_norms(updated_velocities)

        if self.highway_mode:
            updated_velocities[:, 1] = 0.0

        updated_positions = self.vehicle_positions_xy + updated_velocities * dt

        if self.highway_mode:
            updated_positions[:, 1] = self.vehicle_positions_xy[:, 1]

        if self.boundary_mode == "wrap":
            updated_positions[:, 0] = np.mod(updated_positions[:, 0], self.area_length_m)
            updated_positions[:, 1] = np.mod(updated_positions[:, 1], self.area_width_m)
        else:
            updated_positions[:, 0], updated_velocities[:, 0] = self._reflect_coordinate(
                updated_positions[:, 0],
                updated_velocities[:, 0],
                self.area_length_m,
            )
            updated_positions[:, 1], updated_velocities[:, 1] = self._reflect_coordinate(
                updated_positions[:, 1],
                updated_velocities[:, 1],
                self.area_width_m,
            )

        self.vehicle_positions_xy = updated_positions
        self.vehicle_velocities_xy = self._clip_velocity_norms(updated_velocities)
        return self.get_vehicle_positions()

    def compute_dynamic_clusters(self, vehicle_positions, uav_positions, threshold_distance):
        threshold_distance = float(threshold_distance)
        if threshold_distance <= 0.0:
            raise ValueError("threshold_distance must be strictly positive.")

        vehicle_ids, vehicle_matrix = self._normalize_node_positions(
            vehicle_positions,
            expected_dimension=3,
            default_prefix="vehicle",
        )
        uav_ids, uav_matrix = self._normalize_node_positions(
            uav_positions,
            expected_dimension=3,
            default_prefix="uav",
        )

        delta = vehicle_matrix[:, None, :] - uav_matrix[None, :, :]
        distance_matrix_m = np.linalg.norm(delta, axis=2)
        association_matrix = distance_matrix_m <= threshold_distance

        serving_clusters = {
            vehicle_id: [
                uav_ids[uav_index]
                for uav_index in np.flatnonzero(association_matrix[vehicle_index])
            ]
            for vehicle_index, vehicle_id in enumerate(vehicle_ids)
        }

        return {
            "serving_clusters": serving_clusters,
            "association_matrix": association_matrix.astype(np.int8),
            "distance_matrix_m": distance_matrix_m,
            "vehicle_ids": list(vehicle_ids),
            "uav_ids": list(uav_ids),
        }
