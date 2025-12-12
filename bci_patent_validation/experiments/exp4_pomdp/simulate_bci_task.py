"""
Experiment 4: Simulate BCI control task for POMDP vs Classification comparison.

Simulates a 4-target selection task where:
- User intends to select one of 4 targets
- Noisy sensor observations are generated
- Some trials are inherently ambiguous (low SNR)
"""
import numpy as np
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass


@dataclass
class BCIObservation:
    """Single BCI observation."""
    class_probs: np.ndarray  # Softmax probabilities over classes
    true_intent: int
    snr: float
    timestep: int


@dataclass
class BCITrial:
    """Complete BCI trial with multiple observations."""
    true_intent: int
    observations: List[BCIObservation]
    snr: float
    is_ambiguous: bool


class BCITaskSimulator:
    """
    Simulates a BCI control task with noisy observations.

    At each timestep, the simulator generates a noisy observation
    of the user's intent based on the true class and SNR level.
    """

    def __init__(
        self,
        n_classes: int = 4,
        base_snr: float = 2.0,
        ambiguous_snr: float = 0.5,
        ambiguous_prob: float = 0.3,
        max_timesteps: int = 20,
        seed: Optional[int] = None
    ):
        """
        Initialize simulator.

        Args:
            n_classes: Number of target classes
            base_snr: SNR for clear trials (higher = easier)
            ambiguous_snr: SNR for ambiguous trials (lower = harder)
            ambiguous_prob: Probability of a trial being ambiguous
            max_timesteps: Maximum observations per trial
            seed: Random seed
        """
        self.n_classes = n_classes
        self.base_snr = base_snr
        self.ambiguous_snr = ambiguous_snr
        self.ambiguous_prob = ambiguous_prob
        self.max_timesteps = max_timesteps

        if seed is not None:
            np.random.seed(seed)

    def generate_observation(
        self,
        true_intent: int,
        snr: float
    ) -> np.ndarray:
        """
        Generate a noisy observation of user intent.

        Returns softmax probabilities over classes.

        Args:
            true_intent: True class label
            snr: Signal-to-noise ratio

        Returns:
            class_probs: Softmax probabilities (n_classes,)
        """
        # True signal: one-hot with magnitude proportional to SNR
        signal = np.zeros(self.n_classes)
        signal[true_intent] = snr

        # Add Gaussian noise
        noise = np.random.randn(self.n_classes)

        # Combine and apply softmax
        logits = signal + noise
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()

        return probs

    def generate_trial(self, true_intent: Optional[int] = None) -> BCITrial:
        """
        Generate a complete trial with multiple observations.

        Args:
            true_intent: True class label (random if None)

        Returns:
            BCITrial containing observations
        """
        if true_intent is None:
            true_intent = np.random.randint(self.n_classes)

        # Determine if trial is ambiguous
        is_ambiguous = np.random.rand() < self.ambiguous_prob
        snr = self.ambiguous_snr if is_ambiguous else self.base_snr

        observations = []
        for t in range(self.max_timesteps):
            probs = self.generate_observation(true_intent, snr)
            obs = BCIObservation(
                class_probs=probs,
                true_intent=true_intent,
                snr=snr,
                timestep=t
            )
            observations.append(obs)

        return BCITrial(
            true_intent=true_intent,
            observations=observations,
            snr=snr,
            is_ambiguous=is_ambiguous
        )

    def generate_dataset(
        self,
        n_trials: int,
        balanced: bool = True
    ) -> List[BCITrial]:
        """
        Generate a dataset of trials.

        Args:
            n_trials: Number of trials to generate
            balanced: Whether to balance classes

        Returns:
            List of BCITrial objects
        """
        trials = []

        if balanced:
            trials_per_class = n_trials // self.n_classes
            for c in range(self.n_classes):
                for _ in range(trials_per_class):
                    trials.append(self.generate_trial(true_intent=c))
        else:
            for _ in range(n_trials):
                trials.append(self.generate_trial())

        np.random.shuffle(trials)
        return trials


class ClassifierAgent:
    """
    Myopic classifier agent that decides immediately.

    At each timestep, simply selects the class with highest probability.
    No temporal integration.
    """

    def __init__(self, n_classes: int = 4):
        self.n_classes = n_classes

    def decide(self, trial: BCITrial, max_steps: int = 1) -> Tuple[int, int]:
        """
        Make a decision on the given trial.

        Args:
            trial: BCITrial with observations
            max_steps: Number of observations to use

        Returns:
            decision: Predicted class
            n_steps: Number of steps used
        """
        # Just use the first observation
        obs = trial.observations[0]
        decision = obs.class_probs.argmax()
        return decision, 1


class POMDPAgent:
    """
    POMDP agent that maintains belief state and waits for confidence.

    Uses Bayesian belief update and decides when confidence threshold is met.
    """

    def __init__(
        self,
        n_classes: int = 4,
        confidence_threshold: float = 0.8,
        time_penalty: float = 0.01
    ):
        """
        Initialize POMDP agent.

        Args:
            n_classes: Number of classes
            confidence_threshold: Minimum confidence to make decision
            time_penalty: Penalty per timestep (for ITR calculation)
        """
        self.n_classes = n_classes
        self.confidence_threshold = confidence_threshold
        self.time_penalty = time_penalty

    def decide(self, trial: BCITrial, max_steps: Optional[int] = None) -> Tuple[int, int]:
        """
        Make a decision using belief-state tracking.

        Args:
            trial: BCITrial with observations
            max_steps: Maximum steps to use (defaults to all)

        Returns:
            decision: Predicted class
            n_steps: Number of steps used
        """
        if max_steps is None:
            max_steps = len(trial.observations)

        # Initialize uniform prior
        belief = np.ones(self.n_classes) / self.n_classes

        for t, obs in enumerate(trial.observations[:max_steps]):
            # Bayesian update: P(intent|obs) ∝ P(obs|intent) * P(intent)
            # Using observation probabilities as likelihood
            likelihood = obs.class_probs
            belief = belief * likelihood
            belief = belief / belief.sum()

            # Check if confident enough to decide
            if belief.max() >= self.confidence_threshold:
                return belief.argmax(), t + 1

        # If max steps reached, decide based on final belief
        return belief.argmax(), max_steps


def evaluate_agent(
    agent,
    trials: List[BCITrial],
    trial_duration: float = 1.0
) -> Dict[str, float]:
    """
    Evaluate an agent on a set of trials.

    Args:
        agent: Agent with decide() method
        trials: List of BCITrial objects
        trial_duration: Base duration per observation in seconds

    Returns:
        Dictionary with accuracy, avg_time, throughput metrics
    """
    correct = 0
    total_steps = 0
    ambiguous_correct = 0
    ambiguous_total = 0

    for trial in trials:
        decision, n_steps = agent.decide(trial)

        if decision == trial.true_intent:
            correct += 1
            if trial.is_ambiguous:
                ambiguous_correct += 1

        if trial.is_ambiguous:
            ambiguous_total += 1

        total_steps += n_steps

    n_trials = len(trials)
    accuracy = correct / n_trials
    ambiguous_accuracy = ambiguous_correct / ambiguous_total if ambiguous_total > 0 else 0
    avg_time = (total_steps / n_trials) * trial_duration

    # Information transfer rate
    n_classes = 4
    if accuracy > 0 and accuracy < 1:
        bits_per_trial = np.log2(n_classes) + accuracy * np.log2(accuracy) + \
                        (1 - accuracy) * np.log2((1 - accuracy) / (n_classes - 1))
    elif accuracy == 1:
        bits_per_trial = np.log2(n_classes)
    else:
        bits_per_trial = 0

    throughput = (bits_per_trial / avg_time) * 60  # bits per minute

    return {
        'accuracy': accuracy,
        'ambiguous_accuracy': ambiguous_accuracy,
        'avg_time': avg_time,
        'throughput': throughput,
        'n_ambiguous': ambiguous_total
    }


def run_pomdp_experiment(
    n_trials: int = 500,
    base_snr: float = 2.0,
    ambiguous_snr: float = 0.5,
    ambiguous_prob: float = 0.3,
    confidence_threshold: float = 0.8,
    seed: int = 42
) -> Dict:
    """
    Run the POMDP vs Classification experiment.

    Returns:
        Results dictionary with metrics for both agents
    """
    # Create simulator
    simulator = BCITaskSimulator(
        n_classes=4,
        base_snr=base_snr,
        ambiguous_snr=ambiguous_snr,
        ambiguous_prob=ambiguous_prob,
        max_timesteps=20,
        seed=seed
    )

    # Generate trials
    trials = simulator.generate_dataset(n_trials, balanced=True)

    # Create agents
    classifier = ClassifierAgent(n_classes=4)
    pomdp = POMDPAgent(
        n_classes=4,
        confidence_threshold=confidence_threshold
    )

    # Evaluate
    classifier_results = evaluate_agent(classifier, trials)
    pomdp_results = evaluate_agent(pomdp, trials)

    return {
        'classifier': classifier_results,
        'pomdp': pomdp_results,
        'n_trials': n_trials,
        'base_snr': base_snr,
        'ambiguous_snr': ambiguous_snr,
        'ambiguous_prob': ambiguous_prob
    }


if __name__ == '__main__':
    results = run_pomdp_experiment(
        n_trials=500,
        base_snr=2.0,
        ambiguous_snr=0.5,
        ambiguous_prob=0.3,
        seed=42
    )

    print("\n=== POMDP vs Classification Results ===\n")
    print(f"{'Metric':<25} {'Classifier':<15} {'POMDP':<15}")
    print("-" * 55)

    for metric in ['accuracy', 'ambiguous_accuracy', 'avg_time', 'throughput']:
        c_val = results['classifier'][metric]
        p_val = results['pomdp'][metric]
        print(f"{metric:<25} {c_val:<15.3f} {p_val:<15.3f}")
