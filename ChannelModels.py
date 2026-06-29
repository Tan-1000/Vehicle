import numpy as np


# ============================================================================
# Fundamental physical constants and typical link-budget defaults.
# All values are expressed in SI units unless the variable name explicitly
# contains "dB", "dBi", or "dBm".
# ============================================================================
C_LIGHT_MPS = 299_792_458.0
BOLTZMANN_CONSTANT_J_PER_K = 1.380649e-23
STANDARD_TEMPERATURE_K = 290.0
THERMAL_NOISE_PSD_W_PER_HZ = BOLTZMANN_CONSTANT_J_PER_K * STANDARD_TEMPERATURE_K
THERMAL_NOISE_PSD_DBM_PER_HZ = 10.0 * np.log10(THERMAL_NOISE_PSD_W_PER_HZ) + 30.0

# UAV <-> Vehicle fast-fading link defaults.
UAV_VEHICLE_CARRIER_FREQ_HZ = 5.9e9
UAV_VEHICLE_TX_POWER_DBM = 23.0
UAV_VEHICLE_TX_GAIN_DBI = 5.0
UAV_VEHICLE_RX_GAIN_DBI = 2.0
UAV_VEHICLE_SHADOWING_STD_DB = 3.0

# UAV <-> Cloud backhaul defaults.
BACKHAUL_CARRIER_FREQ_HZ = 5.8e9
BACKHAUL_TX_POWER_DBM = 27.0
BACKHAUL_TX_GAIN_DBI = 15.0
BACKHAUL_RX_GAIN_DBI = 15.0
BACKHAUL_RX_NOISE_FIGURE_DB = 3.0


class ChannelSimulator:
    """
    PHY channel simulator for ground-to-air access and UAV-to-cloud backhaul.

    Two channel types:
    1. UAV-Vehicle access link (CF-mMIMO):
       - Fast fading, FSPL + log-normal shadowing + Rician fading
    2. UAV-Cloud backhaul link:
       - Geometry-driven FSPL, deterministic Shannon capacity
    """

    def __init__(
        self,
        uav_vehicle_tx_antennas=1,
        uav_vehicle_rx_antennas=1,
        uav_vehicle_carrier_freq_hz=UAV_VEHICLE_CARRIER_FREQ_HZ,
        uav_vehicle_tx_power_dbm=UAV_VEHICLE_TX_POWER_DBM,
        uav_vehicle_tx_gain_dbi=UAV_VEHICLE_TX_GAIN_DBI,
        uav_vehicle_rx_gain_dbi=UAV_VEHICLE_RX_GAIN_DBI,
        uav_vehicle_shadowing_std_db=UAV_VEHICLE_SHADOWING_STD_DB,
        backhaul_carrier_freq_hz=BACKHAUL_CARRIER_FREQ_HZ,
        backhaul_tx_power_dbm=BACKHAUL_TX_POWER_DBM,
        backhaul_tx_gain_dbi=BACKHAUL_TX_GAIN_DBI,
        backhaul_rx_gain_dbi=BACKHAUL_RX_GAIN_DBI,
        backhaul_rx_noise_figure_db=BACKHAUL_RX_NOISE_FIGURE_DB,
        rng_seed=None,
    ):
        self.uav_vehicle_tx_antennas = int(uav_vehicle_tx_antennas)
        self.uav_vehicle_rx_antennas = int(uav_vehicle_rx_antennas)
        self.uav_vehicle_carrier_freq_hz = float(uav_vehicle_carrier_freq_hz)
        self.uav_vehicle_tx_power_dbm = float(uav_vehicle_tx_power_dbm)
        self.uav_vehicle_tx_gain_dbi = float(uav_vehicle_tx_gain_dbi)
        self.uav_vehicle_rx_gain_dbi = float(uav_vehicle_rx_gain_dbi)
        self.uav_vehicle_shadowing_std_db = float(uav_vehicle_shadowing_std_db)

        self.backhaul_carrier_freq_hz = float(backhaul_carrier_freq_hz)
        self.backhaul_tx_power_dbm = float(backhaul_tx_power_dbm)
        self.backhaul_tx_gain_dbi = float(backhaul_tx_gain_dbi)
        self.backhaul_rx_gain_dbi = float(backhaul_rx_gain_dbi)
        self.backhaul_rx_noise_figure_db = float(backhaul_rx_noise_figure_db)

        self.rng = np.random.default_rng(rng_seed)

        if self.uav_vehicle_tx_antennas <= 0 or self.uav_vehicle_rx_antennas <= 0:
            raise ValueError("The UAV-vehicle antenna dimensions must be positive integers.")

    @staticmethod
    def _to_vector(position, name):
        vector = np.asarray(position, dtype=float).reshape(-1)
        if vector.size != 3:
            raise ValueError(f"{name} must contain exactly three coordinates.")
        return vector

    @staticmethod
    def _db_to_linear(value_db):
        return 10.0 ** (value_db / 10.0)

    @staticmethod
    def _linear_to_db(value_linear):
        value_linear = np.maximum(np.asarray(value_linear, dtype=float), 1e-30)
        return 10.0 * np.log10(value_linear)

    @staticmethod
    def _dbm_to_watt(power_dbm):
        return 1e-3 * (10.0 ** (power_dbm / 10.0))

    @staticmethod
    def _watt_to_dbm(power_watt):
        power_watt = np.maximum(np.asarray(power_watt, dtype=float), 1e-30)
        return 10.0 * np.log10(power_watt / 1e-3)

    @staticmethod
    def _distance_3d(tx_pos, rx_pos):
        return np.linalg.norm(tx_pos - rx_pos)

    @staticmethod
    def _fspl_db(distance_m, carrier_freq_hz):
        """
        Friis free-space path loss:
            L_fs = (4 * pi * d / lambda)^2
                 = (4 * pi * d * f_c / c)^2

        In dB:
            L_fs[dB] = 20 log10(4 * pi * d * f_c / c)
        """
        distance_m = max(float(distance_m), 1e-9)
        wavelength_m = C_LIGHT_MPS / float(carrier_freq_hz)
        return 20.0 * np.log10(4.0 * np.pi * distance_m / wavelength_m)

    def get_uav_vehicle_channel(self, uav_pos, vehicle_pos, rician_K_factor):
        """
        Compute the instantaneous UAV-Vehicle complex baseband channel matrix.

        Large-scale attenuation model:
            PL_total[dB] = PL_fs[dB] + X_sigma[dB]

        Small-scale Rician fading model:
            H = sqrt(beta_large) * (
                    sqrt(K/(K+1)) * H_LoS
                  + sqrt(1/(K+1)) * H_NLoS
                )

        Returns
        -------
        dict with keys: distance_m, path_loss_db, channel_matrix, etc.
        """
        uav_pos = self._to_vector(uav_pos, "uav_pos")
        vehicle_pos = self._to_vector(vehicle_pos, "vehicle_pos")
        rician_K_factor = float(rician_K_factor)

        if rician_K_factor < 0.0:
            raise ValueError("rician_K_factor must be non-negative and in linear scale.")

        distance_m = self._distance_3d(uav_pos, vehicle_pos)
        fspl_db = self._fspl_db(distance_m, self.uav_vehicle_carrier_freq_hz)

        shadowing_db = self.rng.normal(loc=0.0, scale=self.uav_vehicle_shadowing_std_db)
        total_path_loss_db = fspl_db + shadowing_db

        tx_gain_linear = self._db_to_linear(self.uav_vehicle_tx_gain_dbi)
        rx_gain_linear = self._db_to_linear(self.uav_vehicle_rx_gain_dbi)
        large_scale_gain_linear = (
            tx_gain_linear
            * rx_gain_linear
            * self._db_to_linear(-total_path_loss_db)
        )

        wavelength_m = C_LIGHT_MPS / self.uav_vehicle_carrier_freq_hz
        propagation_phase = np.exp(-1j * 2.0 * np.pi * distance_m / wavelength_m)

        los_matrix = propagation_phase * np.ones(
            (self.uav_vehicle_rx_antennas, self.uav_vehicle_tx_antennas),
            dtype=np.complex128,
        )

        nlos_matrix = (
            self.rng.standard_normal((self.uav_vehicle_rx_antennas, self.uav_vehicle_tx_antennas))
            + 1j
            * self.rng.standard_normal(
                (self.uav_vehicle_rx_antennas, self.uav_vehicle_tx_antennas)
            )
        ) / np.sqrt(2.0)

        los_weight = np.sqrt(rician_K_factor / (rician_K_factor + 1.0))
        nlos_weight = np.sqrt(1.0 / (rician_K_factor + 1.0))

        channel_matrix = np.sqrt(large_scale_gain_linear) * (
            los_weight * los_matrix + nlos_weight * nlos_matrix
        )

        transmit_power_watt = self._dbm_to_watt(self.uav_vehicle_tx_power_dbm)
        average_received_power_watt = transmit_power_watt * np.mean(np.abs(channel_matrix) ** 2)

        return {
            "distance_m": distance_m,
            "path_loss_db": total_path_loss_db,
            "fspl_db": fspl_db,
            "shadowing_db": shadowing_db,
            "large_scale_gain_linear": large_scale_gain_linear,
            "channel_matrix": channel_matrix,
            "instantaneous_channel_power_gain": np.abs(channel_matrix) ** 2,
            "average_received_power_watt": average_received_power_watt,
            "average_received_power_dbm": float(self._watt_to_dbm(average_received_power_watt)),
        }

    def compute_backhaul_rate(self, uav_pos, cloud_pos, bandwidth_hz):
        """
        Compute UAV-to-cloud backhaul Shannon capacity.

        Simple FSPL-based link budget + Shannon:
            P_r = P_t + G_t + G_r - L_fs  (dBm)
            SNR = P_r - (N0 + 10log10(B) + NF)  (dB)
            C = B * log2(1 + SNR_linear)

        Parameters
        ----------
        uav_pos : array-like of shape (3,)
            UAV position in meters.
        cloud_pos : array-like of shape (3,)
            Cloud server position in meters.
        bandwidth_hz : float
            Backhaul bandwidth in Hz.

        Returns
        -------
        dict with keys: distance_m, path_loss_db, received_power_dbm,
                        snr_db, capacity_bps
        """
        uav_pos = self._to_vector(uav_pos, "uav_pos")
        cloud_pos = self._to_vector(cloud_pos, "cloud_pos")
        bandwidth_hz = float(bandwidth_hz)

        if bandwidth_hz <= 0.0:
            raise ValueError("bandwidth_hz must be strictly positive.")

        distance_m = self._distance_3d(uav_pos, cloud_pos)
        fspl_db = self._fspl_db(distance_m, self.backhaul_carrier_freq_hz)

        received_power_dbm = (
            self.backhaul_tx_power_dbm
            + self.backhaul_tx_gain_dbi
            + self.backhaul_rx_gain_dbi
            - fspl_db
        )

        noise_power_dbm = (
            THERMAL_NOISE_PSD_DBM_PER_HZ
            + 10.0 * np.log10(bandwidth_hz)
            + self.backhaul_rx_noise_figure_db
        )
        snr_db = received_power_dbm - noise_power_dbm
        snr_linear = self._db_to_linear(snr_db)

        capacity_bps = bandwidth_hz * np.log2(1.0 + snr_linear)

        return {
            "distance_m": distance_m,
            "path_loss_db": fspl_db,
            "received_power_dbm": received_power_dbm,
            "noise_power_dbm": noise_power_dbm,
            "snr_db": snr_db,
            "snr_linear": snr_linear,
            "capacity_bps": capacity_bps,
            "capacity_mbps": capacity_bps / 1e6,
        }
