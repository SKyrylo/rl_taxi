import gymnasium as gym
import numpy as np
from tqdm import tqdm
import imageio
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.repocard import metadata_eval_result, metadata_save
import datetime
import json
import random
import pickle
from utils import greedy_policy, epsilon_greedy_policy


class TaxiAgent:
    def __init__(self, config):
        self.env = gym.make(
            config.env_id,
            render_mode = "rgb_array"
        )

        # Save configurations necessary for the agent
        self.config = config

        # Initialize state space and action space
        self.state_space = self.env.observation_space.n 
        self.action_space = self.env.action_space.n 

        # Initialize Q-table
        self.Qtable = np.zeros((self.state_space, self.action_space))
    
    def get_state_space(self):
        return self.state_space
    
    def get_action_space(self):
        return self.action_space
    
    def get_q_table(self):
        return self.Qtable
    
    def train(self):
        for episode in tqdm(range(self.config.n_training_episodes)):
            # Reduce epsilon (because we need less and less exploration)
            epsilon = self.config.min_epsilon + (self.config.max_epsilon - self.config.min_epsilon)*np.exp(-self.config.decay_rate*episode)
            # Reset the environment
            state, info = self.env.reset()
            terminated = False
            truncated = False

            # repeat
            for _ in range(self.config.max_steps):
                # Choose the action At using epsilon greedy policy
                action = epsilon_greedy_policy(
                    self.env,
                    self.Qtable,
                    state,
                    epsilon
                )

                # Take action At and observe Rt+1 and St+1
                # Take the action (a) and observe the outcome state(s') and reward (r)
                new_state, reward, terminated, truncated, info = self.env.step(action)

                # Update Q(s,a):= Q(s,a) + lr [R(s,a) + gamma * max Q(s',a') - Q(s,a)]
                self.Qtable[state][action] += self.config.learning_rate*(reward + self.config.gamma*max(self.Qtable[new_state]) - self.Qtable[state][action])

                # If terminated or truncated finish the episode
                if terminated or truncated:
                    break

                # Our next state is the new state
                state = new_state
        return self.Qtable
    
    def evaluate(self):
        """
        Evaluate the agent for ``n_eval_episodes`` episodes and returns average reward and std of reward.
        """
        episode_rewards = []
        for episode in tqdm(range(self.config.n_eval_episodes)):
            if self.config.eval_seed:
                state, info = self.env.reset(seed=self.config.eval_seed[episode])
            else:
                state, info = self.env.reset()
            step = 0
            truncated = False
            terminated = False
            total_rewards_ep = 0

            for step in range(self.config.max_steps):
                # Take the action (index) that have the maximum expected future reward given that state
                action = greedy_policy(
                    self.Qtable,
                    state
                )
                new_state, reward, terminated, truncated, info = self.env.step(action)
                total_rewards_ep += reward

                if terminated or truncated:
                    break
                state = new_state
            episode_rewards.append(total_rewards_ep)
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)

        return mean_reward, std_reward
    
    def record_video(self, out_directory, fps=1):
        """
        Generate a replay video of the agent
        Args
            out_directory
            fps: how many frame per seconds (with taxi-v3 and frozenlake-v1 we use 1)
        """
        images = []
        terminated = False
        truncated = False
        state, info = self.env.reset(seed=random.randint(0,500))
        img = self.env.render()
        images.append(img)
        while not (terminated or truncated):
            # Take the action (index) that have the maximum expected future reward given that state
            action = np.argmax(self.Qtable[state][:])
            state, reward, terminated, truncated, info = self.env.step(action) # We directly put next_state = state for recording logic
            img = self.env.render()
            images.append(img)
        imageio.mimsave(out_directory, [np.array(img) for i, img in enumerate(images)], fps=fps)

    def push_to_hub(self, hf_token, video_fps=1):
        """
        Evaluate, Generate a video and Upload a model to Hugging Face Hub.
        This method does the complete pipeline:
            - It evaluates the model
            - It generates the model card
            - It generates a replay video of the agent
            - It pushes everything to the Hub
        Args
            video_fps: frames per second to record our video replay (with taxi-v3 and frozenlake-v1 we use 1)
        """
        repo_id = f"{self.config.username}/{self.config.repo_name}"
        _, repo_name = repo_id.split("/")

        eval_env = self.env
        api = HfApi(token=hf_token)

        # Step 1: Create the repo
        repo_url = api.create_repo(
            repo_id=repo_id,
            exist_ok=True,
        )

        # Step 2: Download files
        repo_local_path = Path(snapshot_download(repo_id=repo_id))

        # Step 3: Save the model
        model = {
            "env_id": self.config.env_id,
            "max_steps": self.config.max_steps,
            "n_training_episodes": self.config.n_training_episodes,
            "n_eval_episodes": self.config.n_eval_episodes,
            "eval_seed": self.config.eval_seed,

            "learning_rate": self.config.learning_rate,
            "gamma": self.config.gamma,

            "max_epsilon": self.config.max_epsilon,
            "min_epsilon": self.config.min_epsilon,
            "decay_rate": self.config.decay_rate,

            "qtable": self.Qtable
        }

        # Pickle the model
        with open((repo_local_path) / "q-learning.pkl", "wb") as f:
            pickle.dump(model, f)

        # Step 4: Evaluate the model and build JSON with evaluation metrics
        mean_reward, std_reward = self.evaluate()

        evaluate_data = {
            "env_id": model["env_id"],
            "mean_reward": mean_reward,
            "n_eval_episodes": model["n_eval_episodes"],
            "eval_datetime": datetime.datetime.now().isoformat()
        }

        # Write a JSON file called "results.json" that will contain the
        # evaluation results
        with open(repo_local_path / "results.json", "w") as outfile:
            json.dump(evaluate_data, outfile)

        # Step 5: Create the model card
        env_name = model["env_id"]

        metadata = {}
        metadata["tags"] = [env_name, "q-learning", "reinforcement-learning", "custom-implementation"]

        # Add metrics
        eval = metadata_eval_result(
            model_pretty_name=repo_name,
            task_pretty_name="reinforcement-learning",
            task_id="reinforcement-learning",
            metrics_pretty_name="mean_reward",
            metrics_id="mean_reward",
            metrics_value=f"{mean_reward:.2f} +/- {std_reward:.2f}",
            dataset_pretty_name=env_name,
            dataset_id=env_name,
        )

        # Merges both dictionaries
        metadata = {**metadata, **eval}

        model_card = f"""
        # **Q-Learning** Agent playing1 **{self.config.env_id}**
        This is a trained model of a **Q-Learning** agent playing **{self.config.env_id}** .

        ## Usage

        ```python

        model = load_from_hub(repo_id="{repo_id}", filename="q-learning.pkl")

        # Don't forget to check if you need to add additional attributes (is_slippery=False etc)
        env = gym.make(model["env_id"])
        ```
        """

        readme_path = repo_local_path / "README.md"
        readme = ""
        print(readme_path.exists())
        if readme_path.exists():
            with readme_path.open("r", encoding="utf8") as f:
                readme = f.read()
        else:
            readme = model_card

        with readme_path.open("w", encoding="utf-8") as f:
            f.write(readme)

        # Save our metrics to Readme metadata
        metadata_save(readme_path, metadata)

        # Step 6: Record a video
        video_path = repo_local_path / "replay.mp4"
        self.record_video(video_path, video_fps)

        # Step 7. Push everything to the Hub
        api.upload_folder(
            repo_id=repo_id,
            folder_path=repo_local_path,
            path_in_repo=".",
        )

        print("Your model is pushed to the Hub. You can view your model here: ", repo_url)
