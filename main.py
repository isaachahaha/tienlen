import argparse
import pprint

import rlcard
from rlcard.agents import RandomAgent
from rlcard.utils import set_seed
from rlcard.envs.registration import register, registry

# Register the project-local Tien Len environment.
if 'tienlen' not in registry.env_specs:
    register(
        env_id='tienlen',
        entry_point='env.tienlen:TienLenEnv',
    )

def run(args):
    # Make environment
    env = rlcard.make(
        args.env,
        config={
            'seed': 42,
        }
    )

    # Seed numpy, torch, random
    set_seed(42)

    # Set agents
    if args.agent == 'human':
        from env.agents.human_agent import TienLenHumanAgent

        if args.opponent_agent == 'rule-based':
            from env.agents.rule_based import TienLenRuleBasedAgent

            opponents = [
                TienLenRuleBasedAgent(num_actions=env.num_actions)
                for _ in range(env.num_players)
            ]
        elif args.opponent_agent == 'dqn':
            from env.agents.dqn_agent import TienLenDQNAgent

            opponents = [
                TienLenDQNAgent(
                    num_actions=env.num_actions,
                    state_shape=env.state_shape[0],
                )
                for _ in range(env.num_players)
            ]
        else:
            opponents = [
                RandomAgent(num_actions=env.num_actions)
                for _ in range(env.num_players)
            ]
        opponents[args.human_seat] = TienLenHumanAgent(
            num_actions=env.num_actions
        )
        env.set_agents(opponents)
    elif args.agent == 'rule-based':
        from env.agents.rule_based import TienLenRuleBasedAgent

        agent = TienLenRuleBasedAgent(num_actions=env.num_actions)
        env.set_agents([agent for _ in range(env.num_players)])
    else:
        agent = RandomAgent(num_actions=env.num_actions)
        env.set_agents([agent for _ in range(env.num_players)])

    # Generate data from the environment
    trajectories, player_wins = env.run(is_training=False)
    # Print out the trajectories
    print('\nTrajectories:')
    print(trajectories)
    print('\nSample raw observation:')
    pprint.pprint(trajectories[0][0]['raw_obs'])
    print('\nSample raw legal_actions:')
    pprint.pprint(trajectories[0][0]['raw_legal_actions'])
    print('\nPlayer payoffs:')
    pprint.pprint(player_wins)

if __name__ == '__main__':
    parser = argparse.ArgumentParser("Random example in RLCard")
    parser.add_argument(
        '--env',
        type=str,
        default='leduc-holdem',
        choices=[
            'blackjack',
            'leduc-holdem',
            'limit-holdem',
            'doudizhu',
            'mahjong',
            'no-limit-holdem',
            'uno',
            'gin-rummy',
            'bridge',
            'tienlen',
        ],
    )
    parser.add_argument(
        '--agent',
        choices=['random', 'rule-based', 'human'],
        default='random',
        help='Agent used for every player, or one human seat in Tien Len',
    )
    parser.add_argument(
        '--human-seat',
        type=int,
        default=0,
        help='Player seat for the human when --agent human (default: 0)',
    )
    parser.add_argument(
        '--opponent-agent',
        choices=['random', 'rule-based', 'dqn'],
        default='random',
        help='Bot used for the other seats when --agent human',
    )

    args = parser.parse_args()
    if args.agent == 'rule-based' and args.env != 'tienlen':
        parser.error('--agent rule-based requires --env tienlen')
    if args.opponent_agent == 'rule-based' and args.env != 'tienlen':
        parser.error('--opponent-agent rule-based requires --env tienlen')
    if args.opponent_agent == 'dqn' and args.env != 'tienlen':
        parser.error('--opponent-agent dqn requires --env tienlen')
    if args.agent == 'human':
        if args.env != 'tienlen':
            parser.error('--agent human requires --env tienlen')
        if not 0 <= args.human_seat < 4:
            parser.error('--human-seat must be between 0 and 3')

    run(args)