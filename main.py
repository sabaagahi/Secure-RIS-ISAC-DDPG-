import numpy as np
import torch
import os
import random                      # [SYNC] Environment از random استفاده می‌کند
import argparse
import matplotlib.pyplot as plt
from tqdm import tqdm

np.random.seed(8888)
torch.manual_seed(8888)
parser = argparse.ArgumentParser()
parser.add_argument("--method", default="DDPG_MC")
parser.add_argument("--seed", default=0, type=int)
parser.add_argument("--start_timesteps", default=1e4, type=int)
parser.add_argument("--eval_freq", default=1e3, type=float)
parser.add_argument("--max_timesteps", default=1e6, type=float)
parser.add_argument("--save_models", action="store_true")
parser.add_argument("--expl_noise", default=0.0, type=float)
parser.add_argument("--batch_size", default=64, type=int)
parser.add_argument("--discount", default=0.99, type=float)
parser.add_argument("--tau", default=0.005, type=float)
parser.add_argument('--actor_lr', type=float, default=1e-3)
parser.add_argument('--critic_lr', type=float, default=1e-3)
parser.add_argument('--aux_lr', type=float, default=1e-3)
parser.add_argument('--weight_decay', type=float, default=1e-4)
parser.add_argument("--policy_noise", default=0.2, type=float)
parser.add_argument("--noise_clip", default=0.5, type=float)
parser.add_argument("--gpu_id", default=0, type=int)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args = parser.parse_args(args=[])

Nb = 4      # antennas at BS
Q = 1       # radar beams
Mx = 10      # IRS rows
Mz = 10     # IRS columns
Ns = Mx * Mz
K = 1       # users
gamma_db = 10
gammaR_db = 0
sigma_db = -90 - 30
Pmax_db = 40 - 30
epsilon = 1e-3
zeta = 0.001
eta_BP = 500

learningrate = 0.00009
eps = 0.9
batch_size = 64
gamma = 0.99
nepisodes = 500
nsteps = 200
DDPG_layer1_size = 512
DDPG_layer2_size = 256
cuda = 0

# ===================== [SYNC] ابعاد هماهنگ با Environment =====================
# تعداد جریان‌ها: c(K) + t(Q) + AN(1) + los(1)
S = K + Q + 2
# action = جهت‌ها (2*Nb*S) + تقسیم توان (S) + توان کل BS (1) + فاز IRS (Ns)
action_size = 2 * Nb * S + S + 1 + Ns                      # = 137
# state = کانال‌ها + [obj, sinrC(K), beam, beam_los, sinrR, sinrlos] + beam_metrics (3*S) + action
state_size = (2 * ((Nb * Ns) + (K * Nb) + (K * Ns) + Ns + Nb)
              + 1 + K + 1 + 1 + 1 + 1
              + 3 * S
              + action_size)                               # = 1371
# ==============================================================================
max_action = 1.0
training_steps = 50
maximum_steps = 300

lr_2 = 0.001
noise_clip_2 = 0.5
policy_delay_2 = 2
policy_noise_2 = 0.2
batch_size_2 = 64
gamma_2 = 0.99
polyak_2 = 0.995
directory_2 = "/home/saba_agahi78/ISAC_Project/SaveWeights"

if not os.path.exists(directory_2):
    os.makedirs(directory_2)


class main():
    def __init__(self, TT):
        self.TT = TT  # episodes
        self.sinrC = np.zeros(K)
        self.sinrR = 0
        self.sinrlos = 0
        self.obj = 0
        self.xTilde = 0
        self.beampattern = 0
        self.beampattern_los = 0
        self.sinrC_mem = []
        self.beampattern_mem = []
        self.beampattern_los_mem = []
        self.sinrR_mem = []
        self.sinrlos_mem = []
        self.obj_mem = []
        self.reward_mem = []
        self.reward_mem_step = []
        self.t = 0
        self.u = 0
        self.xTilde_mem = []
        self.max_success_rate_C = -1.0
        self.max_success_rate_R = -1.0
        self.max_reward = -np.inf
        self.agent = Agent(alpha=0.00004, beta=0.0004, input_dims=state_size, tau=0.001,
                           n_actions=action_size, gamma=0.99, max_size=500000,
                           C_fc1_dims=1024, C_fc2_dims=512, C_fc3_dims=256,
                           A_fc1_dims=1024, A_fc2_dims=512, batch_size=64, n_agents=1)

        self.var_noise = 1
        self.decay_noise = 0.99913
        self.env = Environment(
            Nb=Nb, Q=Q, Mx=Mx, Mz=Mz, K=K,
            gamma_db=gamma_db,
            gammaR_db=gammaR_db,
            sigma_db=sigma_db,
            Pmax_db=Pmax_db,
            epsilon=epsilon,
            zeta=zeta,
            state_dim=state_size,
            action_dim=action_size,
            eta_BP=eta_BP)
        # ---- noise-free evaluation (additive only) ----
        self.eval_every = 10          # هر چند episode یک ارزیابی
        self.eval_hist = []
    def evaluate(self):
        """یک episode کامل بدون نویز و بدون یادگیری؛ میانگین هر متریک روی maximum_steps."""
        keys = ['reward', 'obj', 'sinrC', 'sinrR', 'sinrlos', 'beam', 'beam_los', 'power']
        acc = {k: 0.0 for k in keys}
        np_state, py_state = np.random.get_state(), random.getstate()   # دست‌نخورده ماندن RNG آموزش

        sinrC, sinrR, sinrlos = np.zeros(K), 0, 0
        sinrR_list, sinrC_list = [], []
        sinrR_min, sinrC_max = db2pow(gammaR_db), db2pow(gamma_db)
        state = self.env.state_cal(
            sinrC=sinrC, sinrR=sinrR, sinrlos=sinrlos,
            G=self.env.G, hD=self.env.hD, hR=self.env.hR, gR=self.env.gR, gD=self.env.gD,
            action=np.zeros(action_size), obj=0,
            sinrR_min=sinrR_min, sinrC_max=sinrC_max,
            beampattern=0, beampattern_los=0, bm=np.zeros((S, 3)))

        for _ in range(maximum_steps):
            state = np.reshape(state, (1, state_size))
            action = np.clip(self.agent.choose_action(state), -1.0, 1.0)
            xT, xc, xt, xAN, xlos, phi, beta = self.env.action_cal(action)
            Theta = self.env.gen_Theta(phi, beta)
            sinrC, sinrR, sinrlos = self.env.cal_sinr(Theta, xT, xc, xt, xAN, xlos)
            sinrR_list.append(sinrR); sinrC_list.append(sinrC)
            sinrR_min, sinrC_max = min(sinrR_list), max(sinrC_list)
            (new_state, r, done, chk_x, pw, chk_R, chk_C, obj,
             chk_b, beam, beam_los) = self.env.step(
                xT, xc, xt, xAN, xlos, phi, beta,
                self.env.G, self.env.hD, self.env.hR, self.env.gR, self.env.gD,
                sinrC, sinrR, sinrlos, action, sinrR_min, sinrC_max,
                self.env.eta_BP, self.env.sf)
            for k, v in zip(keys, [r, obj, np.sum(sinrC) / K, sinrR, sinrlos, beam, beam_los, pw]):
                acc[k] += float(v)
            state = new_state

        np.random.set_state(np_state); random.setstate(py_state)
        return {k: v / maximum_steps for k, v in acc.items()}
        

    def _(self):
        action_history = []
        for e in tqdm(range(self.TT), desc="Training Progress"):
            reward = 0
            reward_t = 0
            obj_t = 0
            sinrC_u = 0
            sinrR_t = 0
            sinrlos_t = 0
            nstep = 0
            xTilde_ct = 0
            beampattern_t = 0
            beampattern_los_t = 0
            xTilde_ct_list = []
            xTilde_u = 0
            check_beam_B = 0
            xTilde_u_list = []
            sinrR_t_list = []
            sinrlos_t_list = []
            sinrC_u_list = []
            check_sinrR_t = 0
            check_sinrC_u = 0
            check_xTilde_ct = 0
            check_xTilde_ct_2 = 0
            check_xTilde_u = 0
            check_xTilde_u_2 = 0
            check_sinrR_t_10 = 0
            check_sinrC_u_10 = 0
            flag = False
            sinrR_min = db2pow(gamma_db)
            sinrC_max = db2pow(gammaR_db)

            # [SYNC] state_cal حالا پارامتر bm (S x 3) هم می‌خواهد
            state = self.env.state_cal(
                sinrC=self.sinrC,
                sinrR=self.sinrR,
                sinrlos=self.sinrlos,
                G=self.env.G,
                hD=self.env.hD,
                hR=self.env.hR,
                gR=self.env.gR,
                gD=self.env.gD,
                action=np.zeros(action_size),
                obj=0,
                sinrR_min=sinrR_min,
                sinrC_max=sinrC_max,
                beampattern=0,
                beampattern_los=0,
                bm=np.zeros((S, 3)))

            episode_actions = []
            while not flag and nstep < maximum_steps:
                state = np.reshape(state, (1, state_size))
                #self.var_noise = self.var_noise * self.decay_noise
                action = self.agent.choose_action(state)
                action = action + (np.random.randn(action_size) * self.var_noise)
                action = np.clip(action, -1.0, 1.0)
                episode_actions.append(action.copy())

                xTilde, xTilde_c, xTilde_t, xTilde_AN, xTilde_los, phi, beta = self.env.action_cal(action)
                Theta = self.env.gen_Theta(phi, beta)
                self.sinrC, self.sinrR, self.sinrlos = self.env.cal_sinr(
                    Theta, xTilde, xTilde_c, xTilde_t, xTilde_AN, xTilde_los)
                sinrR_t_list.append(self.sinrR)
                sinrlos_t_list.append(self.sinrlos)
                sinrC_u_list.append(self.sinrC)
                sinrR_min = min(sinrR_t_list)
                sinrC_max = max(sinrC_u_list)

                (new_state, reward_t, done, check_xTilde, com_xTilde_step, check_sinrR,
                 check_sinrC, obj, check_beam, beampattern, beampattern_los) = self.env.step(
                    xTilde, xTilde_c, xTilde_t, xTilde_AN, xTilde_los, phi, beta,
                    self.env.G, self.env.hD, self.env.hR, self.env.gR, self.env.gD,
                    self.sinrC, self.sinrR, self.sinrlos, action,
                    sinrR_min, sinrC_max, self.env.eta_BP, self.env.sf)

                obj_t += obj
                sinrR_t += self.sinrR
                sinrlos_t += self.sinrlos
                sinrC_u += np.sum(self.sinrC) / K
                beampattern_t += beampattern
                beampattern_los_t += beampattern_los
                xTilde_ct += com_xTilde_step
                xTilde_ct_list.append(com_xTilde_step)

                if check_sinrC == 1:
                    check_sinrC_u += 1
                if check_sinrR == 1:
                    check_sinrR_t += 1
                if check_xTilde == 1:
                    check_xTilde_ct += 1
                if check_xTilde == 2:
                    check_xTilde_ct_2 += 1
                if check_sinrC == 10:
                    check_sinrC_u_10 += 1
                if check_sinrR == 10:
                    check_sinrR_t_10 += 1
                if check_beam == 1:
                    check_beam_B += 1

                reward += reward_t
                self.reward_mem_step.append(reward_t)
                new_state = np.reshape(new_state, (1, state_size))

                self.agent.remember(state, action, reward_t, new_state, done)
                state = new_state.copy()
                if nstep == 1:
                    print("State Shape:", state.shape)
                    print("Action Shape:", action.shape)
                    print("Reward Type:", type(reward_t))
                self.agent.learn()
                self.var_noise = max(0.05, self.var_noise * self.decay_noise)
                #if self.var_noise > 0.01:
                    #self.var_noise *= self.decay_noise
                nstep += 1

            print(f"--- Episode {e} Finished | Final Noise: {self.var_noise:.6f} ---")
            action_history.extend(episode_actions)
            if e >= 50:
                recent_actions = np.array(action_history[-100:])
                action_mean = np.mean(np.abs(recent_actions))
                action_std = np.std(recent_actions)

                print(f"\n📊 Action Stats - Mean: {action_mean:.4f}, Std: {action_std:.4f}")

                if action_std < 0.05 and action_mean < 0.1:
                    print(f"\n🛑 توقف خودکار در Episode {e}:")
                    print(f"   - Action Std: {action_std:.4f} (خیلی کم - حول صفر)")
                    print(f"   - Action Mean: {action_mean:.4f} (نزدیک صفر)")
                    print(f"   - یادگیری کُند تشخیص داده شد!")

                    plt.figure(figsize=(12, 4))

                    plt.subplot(1, 2, 1)
                    plt.hist(recent_actions.flatten(), bins=50, alpha=0.7, color='red')
                    plt.axvline(0, color='black', linestyle='--', linewidth=2, label='Zero')
                    plt.title(f'Action Distribution (Episode {e})')
                    plt.xlabel('Action Value')
                    plt.ylabel('Frequency')
                    plt.legend()
                    plt.grid(True, alpha=0.3)

                    plt.subplot(1, 2, 2)
                    plt.plot(recent_actions.flatten(), alpha=0.5, color='blue')
                    plt.axhline(0, color='black', linestyle='--', linewidth=2)
                    plt.title('Recent Actions Timeline')
                    plt.xlabel('Action Index')
                    plt.ylabel('Action Value')
                    plt.grid(True, alpha=0.3)

                    plt.tight_layout()
                    output_dir = os.path.dirname('/home/saba_agahi78/ISAC_Project/early_stop_actions.png')
                    if not os.path.exists(output_dir):
                        os.makedirs(output_dir)
                        print(f"--- Folder {output_dir} created successfully ---")
                    plt.savefig('/home/saba_agahi78/ISAC_Project/early_stop_actions.png', dpi=150)
                    plt.show()

                    print("\n💡 پیشنهادات:")
                    print("   1. increase Learning rate")
                    print("   2. increase Exploration noise")
                    print("   3. increase Reward function")
                    print("   4. increase Network architecture")

                    break

            print(f"G norm  (BS -> Active RIS)   : {np.linalg.norm(self.env.G):.6f}")
            print(f"hD norm (BS -> User)         : {np.linalg.norm(self.env.hD):.6f}")
            print(f"hR norm (Active RIS -> User) : {np.linalg.norm(self.env.hR):.6f}")
            print(f"gR norm (Active RIS -> Radar): {np.linalg.norm(self.env.gR):.6f}")
            print(f"gD norm (BS -> Target LoS)   : {np.linalg.norm(self.env.gD):.6f}")
            print(f"xTilde_c                     : {np.linalg.norm(xTilde_c):.6f}")
            print(f"xTilde_t                     : {np.linalg.norm(xTilde_t):.6f}")
            print(f"xTilde_AN                    : {np.linalg.norm(xTilde_AN):.6f}")
            print(f"xTilde_los                   : {np.linalg.norm(xTilde_los):.6f}")
            print(f"Theta                        : {np.linalg.norm(Theta.cpu().numpy()):.6f}")
            print(f"phi                          : {np.linalg.norm(phi):.6f}")
            print(f"beta                         : {np.linalg.norm(beta):.6f}")
            print(f"\nPower consumed (this step)  : {com_xTilde_step:.6f}")
            print(f"Beampattern (avg episode)    : {beampattern_t/maximum_steps:.6f}")
            print(f"Beampattern LoS (avg episode): {beampattern_los_t/maximum_steps:.6f}")
            print(f"check_beam==1 count          : {check_beam_B}/{maximum_steps}")
            print("=========================  ")
            self.reward_mem.append(reward / maximum_steps)
            self.obj_mem.append(obj_t / maximum_steps)
            self.sinrR_mem.append(sinrR_t / maximum_steps)
            self.sinrlos_mem.append(sinrlos_t / maximum_steps)
            self.sinrC_mem.append(sinrC_u / maximum_steps)
            self.xTilde_mem.append(xTilde_ct / maximum_steps)
            self.beampattern_mem.append(beampattern_t / maximum_steps)
            self.beampattern_los_mem.append(beampattern_los_t / maximum_steps)
            if (e + 1) % self.eval_every == 0:
                ev = self.evaluate()
                ev['episode'] = e
                self.eval_hist.append(ev)            
            self.action_history = action_history
            current_avg_reward = np.mean(self.reward_mem[-10:])
            sr_C = check_sinrC_u / maximum_steps
            sr_R = check_sinrR_t / maximum_steps
            current_combined_srC = sr_C
            current_combined_srR = sr_R
            best_combined_srR = self.max_success_rate_R
            best_combined_srC = self.max_success_rate_C
            if (current_combined_srC > best_combined_srC or current_combined_srR > best_combined_srR) \
                    and current_avg_reward > self.max_reward:
                self.max_reward = current_avg_reward
                self.max_success_rate_C = sr_C
                self.max_success_rate_R = sr_R
                print(f"--- Best Model Found at Episode {e} (Avg Reward: {self.max_reward:.2f}) ---")
                self.agent.save_models()
            print('episode:', e, 'reward', self.reward_mem[e])
            print('episode:', e, 'obj', self.obj_mem[e])
            print('episode:', e, 'sinrR', self.sinrR_mem[e])
            print('episode:', e, 'sinrlos', self.sinrlos_mem[e])
            print('episode:', e, 'sinrC', self.sinrC_mem[e])
            print(f"Episode {e}: Success Rate = {check_sinrC_u}/{maximum_steps}")

        print('number of times that xTilde constraint has been satisfied:', check_xTilde_ct,
              'number of times that sinrR constraint has been satisfied:', check_sinrR_t,
              'number of times that sinrC constraint has been satisfied:', check_sinrC_u)
        print('number of times that xTilde2 constraint has been satisfied:', check_xTilde_ct_2,
              'number of times that sinrR10,sinrC10 constraint has been satisfied:', check_sinrR_t_10, check_sinrC_u_10,
              'number of times that sinrC10 constraint has been satisfied:', check_sinrC_u_10)
        print('mean power: ', np.mean(xTilde_ct_list))
        print('mean sinrR: ', np.mean(sinrR_t_list))
        print('mean sinrlos: ', np.mean(sinrlos_t_list))
        print('mean sinrC: ', np.mean(sinrC_u_list))
        print('average obj', self.obj_mem[-1])
        print('average beampattern', self.beampattern_mem[-1])
        print('average beampattern los', self.beampattern_los_mem[-1])
        plt.figure(figsize=(12, 5))
        all_actions = np.array(self.action_history)
        plt.subplot(1, 2, 1)
        plt.hist(all_actions.flatten(), bins=50, color='teal', alpha=0.7)
        plt.title('Action Distribution (Check for Zero-Lock)')
        plt.show()
        return (self.obj_mem, self.sinrR_mem, self.sinrC_mem, self.reward_mem, self.xTilde_mem,
                self.reward_mem_step, self.beampattern_mem, self.sinrlos_mem, self.beampattern_los_mem)


TT = 2500
learning_class = main(TT)
(obj_mem, sinrR_mem, sinrC_mem, reward_mem, xTilde_mem, reward_mem_step,
 beampattern_mem, sinrlos_mem, beampattern_los_mem) = learning_class._()


# ---------------- Moving average (طول واقعی اپیزودها در نظر گرفته می‌شود) ----------------
def moving_avg(x, w):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode='valid')


xTilde_2 = max(1, int(TT / 8))
mean_ep_rewardall = moving_avg(reward_mem, xTilde_2)
mean_ep_sinrC_mem = moving_avg(sinrC_mem, xTilde_2)
mean_ep_sinrR_mem = moving_avg(sinrR_mem, xTilde_2)
mean_ep_sinrlos_mem = moving_avg(sinrlos_mem, xTilde_2)
mean_ep_obj_mem = moving_avg(obj_mem, xTilde_2)
mean_ep_beam_mem = moving_avg(beampattern_mem, xTilde_2)
mean_ep_beam_los_mem = moving_avg(beampattern_los_mem, xTilde_2)

plt.plot(mean_ep_rewardall)
plt.xlabel('episode')
plt.ylabel('mean reward')
plt.title('mean reward in each episode')
plt.show()

plt.plot(mean_ep_beam_mem, label='Target (via RIS)')
plt.plot(mean_ep_beam_los_mem, label='Target (LoS)')
plt.axhline(y=eta_BP, color='black', linestyle='--', alpha=0.6, label='eta_BP')
plt.xlabel('episode')
plt.ylabel('mean beampattern')
plt.title('mean beampattern in each episode')
plt.legend()
plt.show()

plt.plot(mean_ep_obj_mem)
plt.xlabel('episode')
plt.ylabel('mean obj')
plt.title('mean obj in each episode')
plt.show()

plt.axhline(y=db2pow(gamma_db), color='blue', linestyle='--', alpha=0.6, label='Comm Threshold')
plt.plot(mean_ep_sinrC_mem, label='Average Comm SINR (sinrC)', color='green', linewidth=2)
plt.xlabel('episode')
plt.ylabel('mean sinrC')
plt.title('mean sinrC in each episode')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

plt.axhline(y=db2pow(gammaR_db), color='red', linestyle='--', alpha=0.6, label='Radar Threshold')
plt.plot(mean_ep_sinrR_mem, label='Average Radar SINR (sinrR)', color='orange', linewidth=2)
plt.plot(mean_ep_sinrlos_mem, label='Average LoS Target SINR (sinrlos)', color='brown', linewidth=2)
plt.xlabel('episode')
plt.ylabel('mean sinrR')
plt.title('mean sinrR in each episode')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

plt.plot(reward_mem_step)
plt.xlabel('step')
plt.ylabel('reward')
plt.title('reward in each step')
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(obj_mem, color='blue')
plt.xlabel('Episode')
plt.ylabel('Average Rate (Objective)')
plt.title('System Objective over Episodes')
plt.grid(True)
plt.show()

plt.figure(figsize=(12, 6))
plt.plot(sinrR_mem, label='Average Radar SINR (sinrR)', color='orange', linewidth=2)
plt.plot(sinrlos_mem, label='Average LoS Target SINR (sinrlos)', color='brown', linewidth=2)
plt.plot(sinrC_mem, label='Average Comm SINR (sinrC)', color='green', linewidth=2)
plt.axhline(y=db2pow(gammaR_db), color='red', linestyle='--', alpha=0.6, label='Radar Threshold')
plt.axhline(y=db2pow(gamma_db), color='blue', linestyle='--', alpha=0.6, label='Comm Threshold')
plt.xlabel('Episode')
plt.ylabel('SINR Value')
plt.title('Evolution of SINR Performance over Episodes')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

fig, ax1 = plt.subplots(figsize=(12, 6))
color = 'tab:blue'
ax1.set_xlabel('Episode')
ax1.set_ylabel('Objective Value', color=color)
ax1.plot(obj_mem, color=color, label='Objective (Data Rate)')
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = 'tab:red'
ax2.set_ylabel('Average Reward', color=color)
ax2.plot(reward_mem, color=color, linestyle=':', label='Average Reward')
ax2.tick_params(axis='y', labelcolor=color)

plt.title('Objective vs. Reward Trend')
fig.tight_layout()
plt.grid(True, alpha=0.2)
plt.show()

plt.figure(figsize=(12, 5))
plt.plot(xTilde_mem, color='purple', label='Transmitted Power')
plt.axhline(y=db2pow(Pmax_db), color='black', linestyle='-', label='P_max Limit')
plt.xlabel('Episode')
plt.ylabel('Power Value')
plt.title('Average Transmitted Power per Episode')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

eh = learning_class.eval_hist
if len(eh) > 0:
    ep = [h['episode'] for h in eh]
    panels = [
        ('reward',   'Reward',               None),
        ('obj',      'Objective (rate)',     None),
        ('sinrC',    'Comm SINR',            db2pow(gamma_db)),
        ('sinrR',    'Radar SINR',           db2pow(gammaR_db)),
        ('sinrlos',  'LoS target SINR',      None),
        ('beam',     'Beampattern (RIS)',    eta_BP),
        ('beam_los', 'Beampattern (LoS)',    eta_BP),
        ('power',    'Transmitted power',    db2pow(Pmax_db)),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    for ax, (key, title, thr) in zip(axes.flat, panels):
        ax.plot(ep, [h[key] for h in eh], marker='o', ms=3, lw=1.5)
        if thr is not None:
            ax.axhline(thr, color='k', ls='--', alpha=0.5)
        ax.set_title(title + ' (noise-free)')
        ax.set_xlabel('episode'); ax.grid(True, alpha=0.3)
    plt.suptitle('agent: noise-free evaluation, all metrics')
    plt.tight_layout(); plt.show()
