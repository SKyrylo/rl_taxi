from config_schema import ConfigSchema
from agent import TaxiAgent
import gymnasium as gym
from pathlib import Path
import argparse
import json
from utils import load_from_hub, evaluate_agent
from dotenv import load_dotenv
load_dotenv()
import os


def main(config):
    agent = TaxiAgent(config)
    
    print(f"There are {agent.get_state_space()} possible states.")
    print(f"There are {agent.get_action_space()} possible actions")

    # Train our Agent
    Qtable_taxi = agent.train()
    print(Qtable_taxi)

    # Evaluate our Agent
    mean_reward, std_reward = agent.evaluate()
    print(f"Mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")

    # Push Agent to Hub
    HF_TOKEN = os.getenv("HF_TOKEN")
    agent.push_to_hub(HF_TOKEN)

    # Load model from Hub
    model = load_from_hub(repo_id="SKyrylo/q-learning-taxi-v3", filename="q-learning.pkl")
    print(model)
    env = gym.make(model["env_id"])

    mean, std = evaluate_agent(env, model["max_steps"], model["n_eval_episodes"], model["qtable"], model["eval_seed"])
    print(f"Mean_reward={mean:.2f} +/- {std:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        help="Path to your config file.",
        default="config.json"
    )
    args = parser.parse_args()

    config_dict = json.loads(Path(args.config).read_text())
    config = ConfigSchema(**config_dict)
    
    main(config)
