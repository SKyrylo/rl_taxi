from pydantic import BaseModel


class ConfigSchema(BaseModel):
    username: str
    repo_name: str
    
    # Training parameters
    n_training_episodes: int   # Total training episodes
    learning_rate: float       # Learning rate

    # Evaluation parameters
    n_eval_episodes: int       # Total number of test episodes

    # DO NOT MODIFY EVAL_SEED
    eval_seed: list[int]       # Evaluation seed, this ensures that all classmates agents are trained on the same taxi starting position
                               # Each seed has a specific starting state

    # Environment parameters
    env_id: str = "Taxi-v3"    # Name of the environment
    max_steps: int = 99        # Max steps per episode
    gamma: float = 0.95        # Discounting rate

    # Exploration parameters
    max_epsilon: float = 1.0   # Exploration probability at start
    min_epsilon: float = 0.05  # Minimum exploration probability
    decay_rate: float = 0.005  # Exponential decay rate for exploration prob
