import torch
from lightzero import MuZeroConfig, MuZeroAgent
from openvla import OpenVLA
from envs.cradle_env import CradleEnv

# ---------------------------------------------------------------------------
# 1. Load the VLA model (7B Llama‑2 + DINOv2) – we use the HF repo identifier.
#    The model is loaded in half‑precision (fp16) to fit on a 24 GB GPU.
# ---------------------------------------------------------------------------

vla = OpenVLA.from_pretrained(
    "openvla/openvla-7b",
    torch_dtype=torch.float16,
    device="cuda",
)

def vla_policy_prior(observation: torch.Tensor, instruction: str = "play the game") -> torch.Tensor:
    """Return a probability distribution over the discrete action space.

    * ``observation`` – a batch of RGB images (B, H, W, C) in uint8.
    * ``instruction`` – a text prompt that can be customised per‑game.
    """
    # Convert to the format expected by OpenVLA (batch of PIL images or tensors)
    # Here we assume observation is a torch tensor on "cuda" with shape (B, C, H, W).
    logits = vla(observation, instruction)
    # Softmax over the action dimension (the model outputs logits per macro‑action).
    probs = torch.softmax(logits, dim=-1)
    return probs

# ---------------------------------------------------------------------------
# 2. LightZero MuZero configuration that plugs the VLA prior.
# ---------------------------------------------------------------------------

config = MuZeroConfig(
    env=CradleEnv(window_title="", resolution=(640, 480)),  # replace with actual game window title
    # LightZero expects the policy prior as a callable that receives the raw observation.
    policy_prior=vla_policy_prior,
    # Use the latent dynamics (MuZero) – we let LightZero infer the latent size.
    dynamics_type="latent",
    # Enable Gumbel‑MuZero for better performance with few simulations.
    gumbel=True,
    num_simulations=30,
    # Training hyper‑parameters – can be tuned later.
    learning_rate=3e-4,
    batch_size=64,
    max_epochs=200,
    # Replay‑buffer settings – prioritize recent high‑reward trajectories.
    replay_buffer_size=500_000,
    replay_ratio=0.7,
    # Use GPU for everything.
    device="cuda",
)

agent = MuZeroAgent(config)

# ---------------------------------------------------------------------------
# 3. Simple helper to run a few self‑play episodes (demo purpose).
# ---------------------------------------------------------------------------

def run_demo(num_episodes: int = 5):
    for ep in range(num_episodes):
        obs, _ = config.env.reset()
        done = False
        total_reward = 0.0
        while not done:
            # Convert observation to torch tensor (C, H, W) and add batch dim.
            obs_tensor = torch.from_numpy(obs).permute(2, 0, 1).unsqueeze(0).float().to("cuda")
            # MuZero agent decides using MCTS + VLA prior.
            action = agent.act(obs_tensor)
            # Execute action in the environment.
            obs, reward, done, _, _ = config.env.step(action)
            total_reward += reward
        print(f"Episode {ep+1}/{num_episodes} – total reward: {total_reward:.2f}")

if __name__ == "__main__":
    run_demo()
