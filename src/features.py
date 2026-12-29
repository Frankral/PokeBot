"""Observations détaillées, ajoutées à la suite des 37 valeurs de base.

Les dégâts et la vitesse sont des ESTIMATIONS : les EV, objets et talents exacts de
l'adversaire sont inconnus.
"""

from poke_env.battle import (
    Effect,
    Field,
    Move,
    MoveCategory,
    PokemonType,
    SideCondition,
    Status,
    Target,
    Weather,
)

STATS = ["hp", "atk", "def", "spa", "spd", "spe"]
BOOSTS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
STATUSES = [Status.BRN, Status.PAR, Status.SLP, Status.FRZ, Status.PSN, Status.TOX]
TYPES = [t for t in PokemonType if t.name not in ("THREE_QUESTION_MARKS", "STELLAR")]
VOLATILES = [Effect.SUBSTITUTE, Effect.LEECH_SEED, Effect.CONFUSION]
WEATHERS = [
    (Weather.SUNNYDAY, Weather.DESOLATELAND),
    (Weather.RAINDANCE, Weather.PRIMORDIALSEA),
    (Weather.SANDSTORM,),
    (Weather.SNOWSCAPE, Weather.HAIL),
]
FIELDS = [
    Field.ELECTRIC_TERRAIN,
    Field.GRASSY_TERRAIN,
    Field.MISTY_TERRAIN,
    Field.PSYCHIC_TERRAIN,
    Field.TRICK_ROOM,
]
HAZARDS = [
    SideCondition.STEALTH_ROCK,
    SideCondition.SPIKES,
    SideCondition.TOXIC_SPIKES,
    SideCondition.STICKY_WEB,
]
HAZARD_REMOVAL = {"rapidspin", "defog", "mortalspin", "tidyup", "courtchange"}
# Talents qui annulent un type d'attaque (pris en compte seulement s'ils sont connus)
IMMUNE_ABILITIES = {
    "levitate": "GROUND",
    "eartheater": "GROUND",
    "flashfire": "FIRE",
    "wellbakedbody": "FIRE",
    "waterabsorb": "WATER",
    "stormdrain": "WATER",
    "dryskin": "WATER",
    "voltabsorb": "ELECTRIC",
    "lightningrod": "ELECTRIC",
    "motordrive": "ELECTRIC",
    "sapsipper": "GRASS",
}

MOVE_FEATURES = 18
ACTIVE_FEATURES = len(BOOSTS) + len(STATUSES) + len(TYPES) + len(STATS) + len(VOLATILES)
MATCHUP_FEATURES = 5
BENCH_FEATURES = 6
SIDE_FEATURES = 8
EXTRA_SIZE = (
    4 * MOVE_FEATURES
    + 2 * ACTIVE_FEATURES
    + MATCHUP_FEATURES
    + 6 * BENCH_FEATURES
    + 2 * SIDE_FEATURES
    + len(WEATHERS)
    + len(FIELDS)
    + 3
)


def boost_factor(stage: int) -> float:
    return (2 + stage) / 2 if stage >= 0 else 2 / (2 - stage)


def stat(mon, name: str) -> float:
    """Statistique réelle si connue (notre équipe), sinon estimation des combats aléatoires."""
    known = (mon.stats or {}).get(name)
    if known and name != "hp":
        return float(known)
    core = (2 * mon.base_stats[name] + 31 + 21) * mon.level // 100
    return float(core + mon.level + 10 if name == "hp" else core + 5)


def speed(mon, side) -> float:
    value = stat(mon, "spe") * boost_factor(mon.boosts["spe"])
    if mon.status == Status.PAR:
        value *= 0.5
    if SideCondition.TAILWIND in side:
        value *= 2
    return value


def is_faster(battle, mine, theirs) -> float:
    faster = speed(mine, battle.side_conditions) > speed(theirs, battle.opponent_side_conditions)
    if Field.TRICK_ROOM in battle.fields:
        faster = not faster
    return 1.0 if faster else 0.0


def damage(battle, attacker, defender, move, defender_side) -> float:
    """Dégâts attendus, en fraction des PV max du défenseur."""
    if attacker is None or defender is None or move.category == MoveCategory.STATUS:
        return 0.0
    multiplier = float(defender.damage_multiplier(move))
    if IMMUNE_ABILITIES.get(defender.ability) == move.type.name:
        multiplier = 0.0
    max_hp = stat(defender, "hp")
    if move.damage == "level":
        return attacker.level / max_hp if multiplier else 0.0
    if not move.base_power:
        return 0.0

    physical = move.category == MoveCategory.PHYSICAL
    attack = "atk" if physical else "spa"
    defense = "def" if move.defensive_category == MoveCategory.PHYSICAL else "spd"
    ratio = (stat(attacker, attack) * boost_factor(attacker.boosts[attack])) / (
        stat(defender, defense) * boost_factor(defender.boosts[defense])
    )
    total = (2 * attacker.level / 5 + 2) * move.base_power * ratio / 50 + 2

    total *= multiplier
    if move.type in attacker.types:
        total *= 1.5
    if physical and attacker.status == Status.BRN:
        total *= 0.5
    screen = SideCondition.REFLECT if physical else SideCondition.LIGHT_SCREEN
    if screen in defender_side or SideCondition.AURORA_VEIL in defender_side:
        total *= 0.5
    sun = any(w in battle.weather for w in WEATHERS[0])
    rain = any(w in battle.weather for w in WEATHERS[1])
    if (sun and move.type.name == "FIRE") or (rain and move.type.name == "WATER"):
        total *= 1.5
    if (sun and move.type.name == "WATER") or (rain and move.type.name == "FIRE"):
        total *= 0.5
    return total * move.expected_hits * move.accuracy / max_hp


def threat(battle, attacker, defender) -> float:
    """Meilleurs dégâts que l'adversaire peut infliger à l'un de nos Pokémon."""
    if attacker is None or defender is None:
        return 0.0
    moves = list(attacker.moves.values())
    best = max((damage(battle, attacker, defender, m, battle.side_conditions) for m in moves), default=0.0)
    # Tant que ses attaques ne sont pas toutes révélées, on suppose une attaque de chacun de ses types
    if len(moves) < 4:
        for kind in attacker.types:
            guess = 80 / 100 * 0.35 * float(defender.damage_multiplier(kind)) * 1.2
            best = max(best, guess)
    return best


def boost_changes(move):
    """(changements sur le lanceur, changements sur la cible)."""
    own, foe = dict(move.self_boost or {}), {}
    if move.boosts:
        (own if move.target == Target.SELF else foe).update(move.boosts)
    for effect in move.secondary:
        if effect.get("chance") == 100:
            own.update(effect.get("self", {}).get("boosts", {}))
            foe.update(effect.get("boosts", {}))
    return own, foe


def move_features(battle, me, opp, move: Move) -> list:
    dealt = damage(battle, me, opp, move, battle.opponent_side_conditions)
    own, foe = boost_changes(move)
    hazard_new = (
        move.side_condition is not None
        and move.side_condition in HAZARDS
        and move.side_condition not in battle.opponent_side_conditions
    )
    return [
        min(dealt, 2.0),
        1.0 if opp and dealt >= opp.current_hp_fraction > 0 else 0.0,
        float(move.accuracy),
        move.priority / 5,
        1.0 if move.category == MoveCategory.PHYSICAL else 0.0,
        1.0 if move.category == MoveCategory.SPECIAL else 0.0,
        move.current_pp / move.max_pp if move.max_pp else 0.0,
        float(move.heal),
        float(move.drain) - float(move.recoil),
        (own.get("atk", 0) + own.get("spa", 0)) / 6,
        (own.get("def", 0) + own.get("spd", 0)) / 6,
        own.get("spe", 0) / 6,
        sum(foe.values()) / 6,
        1.0 if move.status and opp and not opp.status else 0.0,
        1.0 if hazard_new else 0.0,
        1.0 if move.self_switch else 0.0,
        1.0 if move.id in HAZARD_REMOVAL else 0.0,
        1.0 if move.is_protect_move else 0.0,
    ]


def active_features(mon) -> list:
    if mon is None:
        return [0.0] * ACTIVE_FEATURES
    return (
        [mon.boosts[b] / 6 for b in BOOSTS]
        + [1.0 if mon.status == s else 0.0 for s in STATUSES]
        + [1.0 if t in mon.types else 0.0 for t in TYPES]
        + [mon.base_stats[s] / 150 for s in STATS]
        + [1.0 if v in mon.effects else 0.0 for v in VOLATILES]
    )


def side_features(side) -> list:
    return [
        1.0 if SideCondition.STEALTH_ROCK in side else 0.0,
        min(side.get(SideCondition.SPIKES, 0), 3) / 3,
        min(side.get(SideCondition.TOXIC_SPIKES, 0), 2) / 2,
        1.0 if SideCondition.STICKY_WEB in side else 0.0,
        1.0 if SideCondition.REFLECT in side else 0.0,
        1.0 if SideCondition.LIGHT_SCREEN in side else 0.0,
        1.0 if SideCondition.AURORA_VEIL in side else 0.0,
        1.0 if SideCondition.TAILWIND in side else 0.0,
    ]


def extra_features(battle) -> list:
    me, opp = battle.active_pokemon, battle.opponent_active_pokemon
    obs = []

    # 4 attaques, dans le même ordre que les actions 6 à 9
    moves = list(me.moves.values())[:4] if me else []
    available = {m.id for m in battle.available_moves}
    for i in range(4):
        if i < len(moves) and moves[i].id in available:
            obs += move_features(battle, me, opp, moves[i])
        else:
            obs += [0.0] * MOVE_FEATURES

    obs += active_features(me)
    obs += active_features(opp)

    # Duel actuel
    if me and opp:
        danger = threat(battle, opp, me)
        ratio = speed(me, battle.side_conditions) / speed(opp, battle.opponent_side_conditions)
        obs += [
            is_faster(battle, me, opp),
            min(ratio, 4.0),
            min(danger, 2.0),
            1.0 if danger >= me.current_hp_fraction else 0.0,
            len(opp.moves) / 4,
        ]
    else:
        obs += [0.0] * MATCHUP_FEATURES

    # Banc, dans le même ordre que les actions 0 à 5
    team = list(battle.team.values())
    switchable = {m.base_species for m in battle.available_switches}
    for i in range(6):
        mon = team[i] if i < len(team) else None
        if mon is None or mon.base_species not in switchable:
            obs += [0.0] * BENCH_FEATURES
            continue
        best = max(
            (damage(battle, mon, opp, m, battle.opponent_side_conditions) for m in mon.moves.values()),
            default=0.0,
        )
        obs += [
            1.0,
            1.0 if mon.status else 0.0,
            min(best, 2.0),
            min(threat(battle, opp, mon), 2.0),
            is_faster(battle, mon, opp) if opp else 0.0,
            1.0 if mon.item == "heavydutyboots" else 0.0,
        ]

    obs += side_features(battle.side_conditions)
    obs += side_features(battle.opponent_side_conditions)
    obs += [1.0 if any(w in battle.weather for w in group) else 0.0 for group in WEATHERS]
    obs += [1.0 if f in battle.fields else 0.0 for f in FIELDS]
    obs += [min(battle.turn / 50, 4.0), float(bool(battle.trapped)), float(bool(battle.force_switch))]
    return obs
