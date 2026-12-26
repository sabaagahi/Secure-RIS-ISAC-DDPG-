import json
import copy
import torch
import numpy as np
import random
import math


np.random.seed(8888)
torch.manual_seed(8888)
Nb = 4
Q = 1
Mx = 10
Mz = 10
K = 1
gamma_db = 10
gammaR_db = 0
sigma_db = -90 - 30
Pmax_db = 40 - 30
epsilon = 1e-3
zeta = 0.001

eta_BP=500
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Function for dB to power conversion
def db2pow(x):
    """
    :param x: input variable in dB scale
    :return: output in linear scale
    """
    return 10**(0.1*x)


# function for pow2db conversion
def pow2db(x):
    """
    :param x: input variable in linear scale
    :return: output in dB scale
    """
    # returns the power value
    return 10*np.log10(x)


# function to compute path loss
def plCalc(d, alphaHat):
    """
    :param d: distance between transmitter and receiver nodes
    :param alphaHat: path loss exponent
    :return:
    """
    c0 = -30  # path loss in dB at the reference distance
    PL = db2pow(c0) * d**(-alphaHat)  # path loss at a distance of d meters
    return PL

#creat the environment
class Environment:
    def __init__(self, Nb, Q , Mx ,Mz, K, gamma_db, gammaR_db, sigma_db ,Pmax_db , epsilon , zeta,state_dim,action_dim,eta_BP):
        self.Nb = Nb  # number of BS antennas
        self.Q = Q  # number of radar beamformers
        self.Mx = Mx  # number of IRS rows
        self.Mz = Mz  # number of IRS column
        self.Ns = Mx * Mz # number of IRS elements
        self.K = K  # number of communication users
        self.gamma = db2pow(gamma_db)  # SINR threshold for communication users
        self.gammaR =db2pow(gammaR_db)  # SINR threshold for information leakage
        self.eta_BP = eta_BP
        self.sigmaSquare = db2pow(sigma_db)  # average noise power
        self.Pmax = db2pow(Pmax_db) # transmit power budget at BS
        self.epsilon = epsilon  # convergence tolerance
        self.zeta = zeta  # regularization parameter
        self.rf = db2pow(3) # Rician factor
        self.locB = np.array([0, 0, 2.5])  # location of the BS
        self.locS = np.array([20, 0, 2.5])  # location of the IRS
        self.locU_center = np.array([20, 70, 0])  # center location of users in reflection region
        self._generate_user_locations()
        self.dBS, self.dBU, self.dSU = self._calculate_distances()
        self.G, self.hD, self.hR, self.gR,self.gD, self.scaledNoisePower, self.sf,self.scaledactiveNoisePower = self.generate_channels()
        self.e = np.e
        self.pi = np.pi
        self.state_size = state_dim
        self.action_size = action_dim
        self.action_space = []
        for i in range(self.action_size):
            self.action_space.append(random.uniform(0,1))
        self.device = device
        self.G_t = torch.from_numpy(self.G).to(device).to(torch.cfloat)
        self.hD_t = torch.from_numpy(self.hD).to(device).to(torch.cfloat)
        self.hR_t = torch.from_numpy(self.hR).to(device).to(torch.cfloat)
        self.gR_t = torch.from_numpy(self.gR).to(device).to(torch.cfloat)
        self.gD_t = torch.from_numpy(self.gD).to(device).to(torch.cfloat)
        self.noise_t = torch.tensor(self.scaledNoisePower, device=device, dtype=torch.cfloat)
        self.activenoise_t = torch.tensor(self.scaledactiveNoisePower, device=device, dtype=torch.cfloat)
        self.beta_max = 4.0
        self.random_phase = True                      # True: فاز RIS تصادفی | False: فاز از اکشن
        self.phase_mode = "per_step"                  # "per_step" یا "fixed"
        self.rng = np.random.default_rng(1234)        # برای تکرارپذیری
        self.fixed_phi = self.rng.uniform(0, 2*np.pi, self.Ns)

        # ===== پارامترهای جدید (ساختار جهت + توان) =====
        self.S = self.K + self.Q + 2        # تعداد جریان‌ها: c, t, AN, los
        self.rho_max = 1                 # سهم Pmax برای BS (بقیه برای توان IRS فعال)
        self.rho_min = 0.05
        self.p_floor = 0.02                 # کف سهم توان هر جریان (جلوگیری از AN=0)
        self.dir_scale = 1.0                # ضریب کلی پاداش جهت‌دهی r_dir (برای تنظیم/ablation)
        # action_dim = 2*Nb*S + S + 1 + Ns   -> 2*4*4 + 4 + 1 + 100 = 137
        # state_size = 1216 (کانال‌ها) + 6 (obj, sinrC, 2 beampattern, sinrR, sinrlos)
        #              + 3*S (beam metrics = 12) + action_dim (137) = 1371


    # generate communication users at random locations
    def _generate_user_locations(self):
        userRadius = 2  # radius of the user circle
        randRadius = 2 * userRadius * np.random.rand(self.K, )
        randAngle = np.random.rand(self.K)
        xU = self.locU_center[0] + randRadius * np.cos(2 * np.pi * randAngle)
        yU = self.locU_center[1] + randRadius * np.sin(2 * np.pi * randAngle)
        zU = np.ones(self.K) * self.locU_center[2]
        self.locU = np.vstack([xU, yU, zU]).T  # communication user locations


    def _calculate_distances(self):
        dBS = np.linalg.norm(self.locB - self.locS)  # BS-IRS distance
        dBU = np.linalg.norm(self.locB - self.locU, axis=1)  # BS-users distance
        dSU = np.linalg.norm(self.locS - self.locU, axis=1)  # IRS-users distance

        return dBS, dBU, dSU


    def generate_channels(self):
       # BS-IRS channel
       alphaHatBS = 2.2  # path loss exponent
       plBS = plCalc(self.dBS, alphaHatBS)  # path loss
       AoD_BS = np.random.rand()
       AoA_IRS = np.random.rand()
       losBS = (np.exp(-1j * np.pi * np.arange(self.Ns) * np.sin(2 * np.pi * AoA_IRS))[:, None]
              @ np.exp(-1j * np.pi * np.arange(self.Nb) * np.sin(2 * np.pi * AoD_BS))[None, :])  # LoS component
       nlosBS = np.sqrt(0.5) * (np.random.randn(self.Ns, self.Nb) + 1j * np.random.randn(self.Ns, self.Nb))  # NLoS component
       G = np.sqrt(plBS) * (1 / np.sqrt(self.rf + 1)) * (np.sqrt(self.rf) * losBS + nlosBS)  # Rician faded link

       # BS-users channel
       alphaHatBU = 3.6  # path loss exponent
       hD = np.zeros((self.K, self.Nb), dtype=complex)  # memory allocation
       for k in range(self.K):
          plBU = plCalc(self.dBU[k], alphaHatBU)  # path loss
          hD[k, :] = np.sqrt(plBU) * np.sqrt(0.5) * (np.random.randn(1, self.Nb)
                                                    + 1j * np.random.randn(1, self.Nb))  # Rayleigh faded link

       # IRS-users channel
       alphaHatSU = 2.2  # path loss exponent
       hR = np.zeros((self.K, self.Ns), dtype=complex)  # memory allocation
       for k in range(self.K):
           plSU = plCalc(self.dSU[k], alphaHatSU)  # path loss
           AoD_IRS = np.random.rand()
           AoA_U = np.random.rand()
           losR = (np.exp(-1j * np.pi * np.arange(1) * np.sin(2 * np.pi * AoA_U))[:, None]
                 @ np.exp(-1j * np.pi * np.arange(self.Ns) * np.sin(2 * np.pi * AoD_IRS))[None, :])  # LoS component
           nlosR = np.sqrt(0.5) * (np.random.randn(1, self.Ns) + 1j * np.random.randn(1, self.Ns))  # NLoS component
           hR[k, :] = np.sqrt(plSU) * (1 / np.sqrt(self.rf + 1)) * (np.sqrt(self.rf) * losR + nlosR)  # Rician faded link

       # IRS-target channel
       alphaHatST = 2  # path loss exponent
       dST = 10  # distance between IRS and target
       plST = plCalc(dST, alphaHatST)
       thetaLocal = np.radians(-30)  # azimuth angle
       phiLocal = np.radians(40)  # elevation angle

       gR = (np.sqrt(plST) *
              np.kron(np.exp(-1j * 2 * np.pi * 0.5 * np.sin(thetaLocal) * np.cos(phiLocal) * np.arange(self.Mx)),
                      np.exp(-1j * 2 * np.pi * 0.5 * np.sin(thetaLocal) * np.cos(phiLocal) * np.arange(self.Mz))))

       # BS-target channel
       alphaHatBT = 2  # path loss exponent
       dBT = 10  # distance between IRS and target
       plST = plCalc(dBT, alphaHatBT)
       thetaLocal = np.radians(20)  # azimuth angle


       plBT = plCalc(dBT, alphaHatBT)
       aBT = np.exp(-1j * np.pi * np.arange(self.Nb) * np.sin(thetaLocal ))
       gD = np.sqrt(plBT) * aBT

        # ============= Scaling the channels
       sf = 1/ np.amax([abs(np.amax(hD)), abs(np.amax(hR)), abs(np.amax(gR)),abs(np.amax(gD))])
       G = sf * G
       hD = sf * hD
       hR = sf * hR
       gR = sf * gR
       gD = sf * gD
       scaledNoisePower = (sf ** 2) * self.sigmaSquare
       scaledactiveNoisePower = (sf ** 2) * self.sigmaSquare
       #print("G shape:", G.shape)
       #print("hD shape:", hD.shape)
       #print("hR shape:", hR.shape)
       #print("gR shape:", gR.shape)
       print("Scaled Noise:", scaledNoisePower)
       print("scale factor sf**2:", sf**2)
       return G, hD, hR, gR,gD,scaledNoisePower, sf,scaledactiveNoisePower


    def gen_Theta(self, phi,beta): # تبدیل phi به tensor روی device
        phi_t = torch.tensor(phi, dtype=torch.cfloat, device=device)
        # diag(exp(j*phi)) روی GPU
        beta_t = torch.tensor(beta, dtype=torch.float32, device=device)
        beta_t = torch.clamp(beta_t, 0, self.beta_max)  # محدود به βmax
        Theta = beta_t*torch.diag(torch.exp(1j * phi_t))
        return Theta

    def angle(self, matrix):

      angle= np.angle(matrix)
      angle= np.where(angle< 0, angle+ 2*np.pi, angle)

      return angle
    #if k==1
    def cal_sinr(self, Theta, xTilde, xTilde_c, xTilde_t, xTilde_AN,xTilde_los):
        # ===== GPU ONLY FOR MATH =====
        xTilde_torch = torch.tensor(xTilde, dtype=torch.cfloat, device=device)
        xTilde_c_t = torch.tensor(xTilde_c, dtype=torch.cfloat, device=device)
        xTilde_t_t = torch.tensor(xTilde_t, dtype=torch.cfloat, device=device)
        xTilde_t_los = torch.tensor(xTilde_los, dtype=torch.cfloat, device=device)
        xTilde_AN_t = torch.tensor(xTilde_AN, dtype=torch.cfloat, device=device)

        h = self.hD_t + self.hR_t @ Theta @ self.G_t
        g = self.gR_t @ Theta @ self.G_t


        ris_noise_C = self.activenoise_t * torch.norm(self.hR_t @ Theta, dim=1)** 2
        ris_noise_R = self.activenoise_t * torch.norm(self.gR_t @ Theta) ** 2
        sinrNumC = torch.abs(torch.diag(h @ xTilde_c_t[:, 0:self.K])) ** 2
        sinrDenC = (self.noise_t
                    + torch.sum(torch.abs(h @ xTilde_t_t) ** 2, dim=1)
                    + torch.sum(torch.abs(h @ xTilde_AN_t) ** 2, dim=1)
                    +torch.sum(torch.abs(h @ xTilde_t_los) ** 2)
                    + ris_noise_C)

        sinrNumR = torch.abs(g @ (xTilde_c_t[:, 0:self.K])) ** 2
        sinrDenR = (self.noise_t
                    + torch.sum(torch.abs(g @ xTilde_t_t) ** 2)
                    + torch.sum(torch.abs(g @ xTilde_AN_t) ** 2)
                    +torch.sum(torch.abs(g @ xTilde_t_los) ** 2)
                    + ris_noise_R)

        sinrNumlos = torch.abs(self.gD_t @ (xTilde_c_t[:, 0:self.K])) ** 2
        sinrDenlos = (self.noise_t
                    + torch.sum(torch.abs(self.gD_t @ xTilde_t_t) ** 2)
                    + torch.sum(torch.abs(self.gD_t @ xTilde_AN_t) ** 2)
                    + torch.sum(torch.abs(self.gD_t @ xTilde_t_los) ** 2))

        sinrC = torch.abs(sinrNumC / sinrDenC).real
        sinrR = torch.abs(sinrNumR / sinrDenR).real
        sinrlos = torch.abs(sinrNumlos / sinrDenlos).real


        # ===== BACK TO CPU =====
        sinrC = sinrC.detach().cpu().numpy().flatten()  #if k>1 then delet item()
        sinrR = sinrR.detach().cpu().numpy().item()
        sinrlos = sinrlos.detach().cpu().numpy().item()
        return sinrC , sinrR , sinrlos

    def obj(self, sinrC, sinrR,sinrlos):
        """rate_C = np.log2(1 + sinrC)
        rate_R = np.log2(1 + sinrR)
        r_sec_k = np.maximum(rate_C - rate_R, 0)   # [.]^+
        r_sec_min = np.min(r_sec_k) """
        sinrC_step = np.min(sinrC)
        sinr_E = max(sinrR, sinrlos)
        obj = max(0.0, np.log2(1 + sinrC_step) - np.log2(1 + sinr_E))                # اگه K>1، معیار fairness
        return  obj


    def beampattern(self, xTilde, Theta,xTilde_AN):
        xTilde_t = torch.tensor(xTilde, dtype=torch.cfloat, device=device)
        xTilde_AN_t = torch.tensor(xTilde_AN, dtype=torch.cfloat, device=device)

        g = self.gR_t @ Theta @ self.G_t
        beampattern_nlos = torch.real(torch.sum(torch.abs(g[None, :] @ xTilde_t) ** 2)) + \
          torch.real(self.activenoise_t * torch.linalg.norm(self.gR_t @ Theta)**2)
        beampattern = beampattern_nlos.item()


        beampattern_los = torch.real(torch.sum(torch.abs(self.gD_t[None, :] @ xTilde_t) ** 2))
        beampattern_los = beampattern_los.item()
        return beampattern , beampattern_los


    def beam_metrics(self, Theta, X):
        """
        cos^2 زاویه‌ی هر بیم با هر سه کانال (مستقل از مقیاس و توان)
        X: (Nb, S)  ->  خروجی (S, 3) با ستون‌های [h (کاربر), g (Target 2), gD (Target 1)]
        """
        Xt = torch.tensor(X, dtype=torch.cfloat, device=device)           # (Nb, S)
        h  = (self.hD_t + self.hR_t @ Theta @ self.G_t).reshape(-1)       # (Nb,)  برای K=1
        g  = (self.gR_t @ Theta @ self.G_t).reshape(-1)                   # (Nb,)
        gD = self.gD_t.reshape(-1)                                        # (Nb,)

        nx = torch.sum(torch.abs(Xt) ** 2, dim=0) + 1e-30                 # (S,)
        out = []
        for v in (h, g, gD):
            proj = torch.abs(v @ Xt) ** 2                                 # (S,)
            out.append(proj / (torch.norm(v) ** 2 * nx))
        return torch.stack(out, dim=1).detach().cpu().numpy()             # (S, 3)


    def state_cal(self, sinrC, sinrR ,sinrlos,G, hD, hR, gR,gD, action, obj,sinrR_min,sinrC_max,beampattern,beampattern_los,bm):

       state = np.zeros(self.state_size, dtype=float)
       start = 0

       max_channel = 20

       end = start + (self.Nb * self.Ns)
       state[start:end] = np.clip(G.real.flatten() / max_channel, -1, 1)
       start = end

       end = start + (self.Nb * self.Ns)
       state[start:end] = np.clip(G.imag.flatten() / max_channel, -1, 1)
       start = end

       # ---------------- hD (BS-Users Channel) - Real & Imag ----------------
       end = start + (self.K * self.Nb)
       state[start:end] = np.clip(hD.real.flatten() / max_channel, -1, 1)
       start = end

       end = start + (self.K * self.Nb)
       state[start:end] = np.clip(hD.imag.flatten() / max_channel, -1, 1)
       start = end

       # ---------------- hR (IRS-Users Channel) - Real & Imag ----------------
       end = start + (self.K * self.Ns)
       state[start:end] = np.clip(hR.real.flatten() / max_channel, -1, 1)
       start = end

       end = start + (self.K * self.Ns)
       state[start:end] = np.clip(hR.imag.flatten() / max_channel, -1, 1)
       start = end

       # ---------------- gR (IRS-Target Channel) - Real & Imag ----------------
       end = start + self.Ns
       state[start:end] = np.clip(gR.real.flatten() / max_channel, -1, 1)
       start = end

       end = start + self.Ns
       state[start:end] = np.clip(gR.imag.flatten() / max_channel, -1, 1)
       start = end

       # ---------------- gD (BS-Users Channel) - Real & Imag ----------------
       end = start + (1 * self.Nb)
       state[start:end] = np.clip(gD.real.flatten() / max_channel, -1, 1)
       start = end

       end = start + (1 * self.Nb)
       state[start:end] = np.clip(gD.imag.flatten() / max_channel, -1, 1)
       start = end


       # ------------------ Objective (normalized) --------------------
       max_obj = 20
       #max_obj = 100.0
       state[start] = np.clip(obj / max_obj, 0, 1)
       start += 1

       # ------------------ SINR (log scale normalized) ----------------
       #if k>1
       for k in range(self.K):
           sinrC_db = 10 * np.log10(sinrC[k] + 1e-10)
           state[start] = np.clip((sinrC_db + 10) / 50, 0, 1)
           start += 1
       """
       sinrC_mean = np.mean(sinrC)
       sinrC_db = 10 * np.log10(sinrC_mean + 1e-10)
       state[start] = np.clip((sinrC_db + 10) / 50, 0, 1)
       start += 1"""

       # ------------------ beampattern (normalized) --------------------
       max_beam = 50000
       #max_obj = 200.0
       state[start] = np.clip(beampattern/ max_beam, 0, 1)
       start += 1

       # ------------------ beampattern (normalized) --------------------
       max_beam = 50000
       #max_obj = 200.0
       state[start] = np.clip(beampattern_los / max_beam, 0, 1)
       start += 1


       # SINR at target (average)
       sinrR_mean = np.mean(sinrR)
       sinrR_db = 10 * np.log10(sinrR_mean + 1e-10)
       state[start] = np.clip((sinrR_db + 10) / 50, 0, 1)
       start += 1

       # SINR at targetlos (average)
       sinrR_meanlos = np.mean(sinrlos)
       sinrlos_db = 10 * np.log10(sinrR_meanlos + 1e-10)
       state[start] = np.clip((sinrlos_db + 10) / 50, 0, 1)
       start += 1

       # ------------- معیار جهت‌دهی هر بیم نسبت به [h, g, gD]  (S*3 درایه) -------------
       state[start:start + bm.size] = np.clip(bm.flatten(), 0, 1)
       start += bm.size


       end = start + self.action_size
       state[start:end] = action.reshape(self.action_size)
       start = end


       if start != self.state_size:
           print(f"Warning: Index {start} does not match state_size {self.state_size}")
       return state

    """def action_cal(self, action):

       action = action.reshape(self.action_size)
       start = 0

       # 1. Magnitude of beamforming vectors
       end = self.Nb * (self.K + self.Q)
       x_magnitudes = (action[:self.Nb*(self.K+self.Q)] + 1) / 2  # Map [-1,1] to [0,1]
       x_magnitudes = x_magnitudes.reshape(self.Nb, self.K + self.Q)
       start = end

       # 2. Phase of beamforming vectors
       end = start + (self.Nb * (self.K + self.Q))
       x_phases = action[start:end]
       x_phases = x_phases.reshape(self.Nb, self.K + self.Q)
       start = end

       # 3. Construct complex beamforming matrix (polar form)
       xTilde = x_magnitudes * np.exp(1j * 2 * np.pi * x_phases)* (np.sqrt(((self.Pmax)/(self.K + self.Q)))) *0.65
       #xTilde = x_magnitudes * np.exp(1j * 2 * np.pi * x_phases)

       # 4. Apply power constraint (7d): ||X||²_F ≤ Pmax
       current_norm_sq = np.linalg.norm(xTilde, 'fro')**2
       if current_norm_sq > self.Pmax:
           xTilde = xTilde * np.sqrt(self.Pmax / current_norm_sq)

       # 5. IRS phase shifts
       end = start + self.Ns
       phi = (action[start:end] + 1) * np.pi
       phi = phi.reshape(self.Ns)

       return xTilde,xTilde_c,xTilde_t, phi"""

    def action_cal(self, action):
        action = np.nan_to_num(action).flatten()
        S = self.K + self.Q + 2
        n_dir = 2 * self.Nb * S
        total_expected = n_dir + S + 1 + self.Ns

        if len(action) < total_expected:
            print(f"⚠️ Warning: action length {len(action)} < expected {total_expected}")
            action = np.pad(action, (0, total_expected - len(action)), 'constant')
        start = 0

        # ========== جهت‌ها: بردار مختلط برای هر جریان، نرمالایز به طول ۱ ==========
        d = action[start:start + n_dir].reshape(S, 2, self.Nb)
        start += n_dir
        W = (d[:, 0, :] + 1j * d[:, 1, :]).T                          # (Nb, S)
        W_hat = W / (np.linalg.norm(W, axis=0, keepdims=True) + 1e-12)

        # ========== تقسیم توان بین جریان‌ها: softmax + کف توان ==========
        logits = action[start:start + S] * 3.0
        start += S
        z = np.exp(logits - np.max(logits))
        frac = (1 - S * self.p_floor) * z / z.sum() + self.p_floor    # sum(frac) = 1

        # ========== توان کل BS ==========
        rho = self.rho_min + (1 - self.rho_min) * (action[start] + 1) / 2
        start += 1
        P_bs = rho * self.rho_max * self.Pmax
        p = P_bs * frac                                               # (S,)

        # ========== بیم نهایی: ||X[:,i]||^2 = p_i ==========
        X = W_hat * np.sqrt(p)[None, :]                               # (Nb, S)

        xTilde_c = X[:, 0:self.K]
        xTilde_t = X[:, self.K:self.K + self.Q]
        xTilde_AN = X[:, self.K + self.Q:self.K + self.Q + 1]
        xTilde_los = X[:, self.K + self.Q + 1:self.K + self.Q + 2]

        xTilde = X                                                    # ترتیب: c, t, AN, los

        #_____________beta______________________
        beta = np.full(self.Ns, self.beta_max, dtype=float)
        if len(beta) != self.Ns:
            print(f"❌ beta length mismatch: {len(beta)} != {self.Ns}")
            beta = np.ones(self.Ns)

        # ========== IRS Phase Shifts ==========
        # [-1,1] → [0, 2π]
        phi = (action[start:start + self.Ns] + 1) * np.pi
        phi = np.nan_to_num(phi.flatten())

        if len(phi) != self.Ns:
            print(f"❌ phi length mismatch: {len(phi)} != {self.Ns}")
            phi = np.zeros(self.Ns)

        return xTilde, xTilde_c, xTilde_t,xTilde_AN,xTilde_los, phi,beta


    """
    dynamic channel
    def reset(self):
       self._generate_user_locations()
       self.dBS, self.dBU, self.dSU = self._calculate_distances()
       self.G, self.hD, self.hR, self.gR, self.scaledNoisePower, self.sf = self.generate_channels()
       s = np.zeros(self.state_size)
       Theta = self.gen_Theta(phi)
       sinrC, sinrR = self.cal_sinr(Theta, xTilde,xTilde_c,xTilde_t)
       obj = self.obj_calc(xTilde,xTilde_c,xTilde_t,Theta)
       state = self.get_state(xTilde,xTilde_c,xTilde_t phi, sinrC, sinrR, obj)
       return s
       """

    def step(self,xTilde,xTilde_c,xTilde_t ,xTilde_AN,xTilde_los,phi,beta,G, hD, hR, gR,gD, sinrC, sinrR,sinrlos,action,sinrR_min,sinrC_max,eta_BP,sf):
        done = False

        Theta = self.gen_Theta(phi,beta)
        sinrC, sinrR,sinrlos = self.cal_sinr(Theta, xTilde,xTilde_c,xTilde_t,xTilde_AN,xTilde_los)
        beampattern , beampattern_los = self.beampattern( xTilde, Theta,xTilde_AN)



        Theta_np = Theta.detach().cpu().numpy()
        P_bs = np.linalg.norm(xTilde, 'fro')**2
        P_ris = (np.linalg.norm(Theta_np @ self.G @ xTilde, 'fro')**2 )/sf**2
        P_noise_ris = (self.scaledactiveNoisePower * np.linalg.norm(Theta_np, 'fro')**2)/sf**2
        com_xTilde = P_bs + P_ris + P_noise_ris  #power_used

        obj= self.obj(sinrC, sinrR,sinrlos)

        # ------------- معیار جهت‌دهی بیم‌ها -------------
        bm = self.beam_metrics(Theta, xTilde)   # (S,3): سطرها c,t,AN,los ؛ ستون‌ها h,g,gD

        next_state = self.state_cal( sinrC, sinrR , sinrlos, G, hD, hR, gR,gD, action, obj,sinrR_min,sinrC_max,beampattern,beampattern_los,bm)
        sinrC = np.min(sinrC)
        sinrR = max(sinrR,sinrlos)

        reward = 0
        reward1 = 0
        reward += reward1 - sinr_penalty - power_penalty + r_dir - leak_penalty
        return next_state, reward, done, check_xTilde, com_xTilde, check_sinrR, check_sinrC, obj ,check_beam ,beampattern,beampattern_los

        return next_state, reward, done, check_xTilde, com_xTilde, check_sinrR, check_sinrC, obj ,check_beam ,beampattern,beampattern_los
