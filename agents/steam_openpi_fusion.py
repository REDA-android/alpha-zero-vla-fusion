import torch
from lightzero import MuZeroConfig, MuZeroAgent
from openpi import OpenPI  # assuming the repo provides an OpenPI class
from steve1 import Steve1Env  # wrapper provided by STEVE-1 repository

# ---------------------------------------------------------------------------
# Load OpenPI (Vision‑Language‑Action model for robotics) – we use the 7B checkpoint.
# OpenPI returns logits for a continuous action space; we will discretise
# into a small set of macro‑actions suitable for the Minecraft environment.
# ---------------------------------------------------------------------------

openpi = OpenPI.from_pretrained(
    "openpi/openpi-7b",
    torch_dtype=torch.float16,
    device="cuda",
)

def openpi_policy_prior(observation: torch.Tensor, instruction: str = "play Minecraft") -> torch.Tensor:
    """Convert a Minecraft frame + textual instruction into a discrete action prior.

    * ``observation`` – (B, C, H, W) tensor of RGB pixels.
    * The model outputs a continuous action vector; we bucket it into 12
      macro‑actions (move/turn/jump etc.) and return a probability distribution.
    """
    # OpenPI expects a batch of images + text; we forward the tensor directly.
    continuous_logits = openpi(observation, instruction)
    # Simple discretisation: apply k‑means centroids (pre‑computed) – here we
    # just take the top‑k logits as a proxy for discrete actions.
    topk = torch.topk(continuous_logits, k=12, dim=-1).values
    probs = torch.softmax(topk, dim=-1)
    return probs

# ---------------------------------------------------------------------------
# STEVE‑1 provides a Minecraft gym‑style environment (pixel observations).
# ---------------------------------------------------------------------------

env = Steve1Env()

# ---------------------------------------------------------------------------
# LightZero MuZero configuration – we keep the same settings as the generic
# demo but swap the policy_prior to OpenPI.
# ---------------------------------------------------------------------------

config = MuZeroConfig(
    env=env,
    policy_prior=openpi_policy_prior,
    dynamics_type="latent",
    gumbel=True,
    num_simulations=20,   # Minecraft frames are slower, fewer sims are fine
    learning_rate=3e-4,
    batch_size=32,
    max_epochs=150,
    replay_buffer_size=300_000,
    device="cuda",
)

agent = MuZeroAgent(config)

# ---------------------------------------------------------------------------
# Demo: run a few self‑play episodes in Minecraft using the OpenPI prior.
# ---------------------------------------------------------------------------

def run_demo(num_episodes: int = 3):
    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0.0
        while not done:
            # Convert obs (numpy) to torch tensor (B, C, H, W)
            obs_tensor = torch.from_numpy(obs).permute(2, 0, 1).unsqueeze(0).float().to("cuda")
            action = agent.act(obs_tensor)
            obs, reward, done, _, _ = env.step(action)
            total_reward += reward
        print(f"[OpenPI+STEVE-1] Episode {ep+1}/{num_episodes} – reward: {total_reward:.2f}")

if __name__ == "__main__":
    run_demo()
