# Quantum_Bayesian_Causal_Structure 



# ============================================================
# Quantum_Bayesian_Causal_Structure_V1.py
#
# Quantum Dynamic Bayesian Network
# Bayesian Structure Learning
# Conditional Mutual Information
# Quantum Bayesian Model Averaging
# Exact Factorized MAP Decoding
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro - 16 GB RAM
#
# Lokalna kvantna simulacija.
#
# Svaki CSV se obradjuje nezavisno.
# Redosled: od najstarijeg do najnovijeg kola.
#
# Naucene veze predstavljaju statisticke zavisnosti.
# Same po sebi ne dokazuju uzrocnost.
# ============================================================


import random
import csv
import math
import heapq

from pathlib import Path
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)


# ============================================================
# 1. KONFIGURACIJA
# ============================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_2990.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4736_k99_loto_plus_1746.csv"),
)



N = 39
K = 7

MAX_RUN = 4

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

DETAILS = False

EPS = 1.0e-12
TOL = 1.0e-9

# Maksimalna velicina komponente naucenog grafa.

BLOCK_GRID = (
    3,
    4,
    5,
)

# Intenzitet empirijskog Bajesovog objedinjavanja
# uslovnih raspodela.

SHRINKAGE_GRID = (
    24.0,
    96.0,
    384.0,
)

# Temperatura relativnih tezina dve strukture.

TEMPERATURE_GRID = (
    1.0,
    4.0,
)

# Stabilizacija osnovnih lokalnih raspodela.

BASE_STRENGTH = 32.0


# ============================================================
# 2. STRUKTURE PODATAKA
# ============================================================

@dataclass(frozen=True)
class Parameters:

    block_size: int
    shrinkage: float
    temperature: float


@dataclass
class GraphBlock:

    nodes: tuple
    parents: tuple
    temporal: tuple
    scores: tuple


@dataclass
class LearnedBlock:

    graph: GraphBlock
    tables: np.ndarray
    structure_probability: float


@dataclass
class QuantumBlock:

    nodes: tuple
    temporal: tuple
    probabilities: np.ndarray
    bits: np.ndarray
    cardinalities: np.ndarray
    masks: tuple
    local_masks: np.ndarray


@dataclass
class Result:

    filename: str
    parameters: Parameters
    validation_loss: float
    validation_hits: float
    test_loss: float
    test_hits: float
    prediction: tuple
    log_probability: float
    marginals: np.ndarray
    graph_signature: tuple


# ============================================================
# 3. UCITAVANJE CSV-a
# ============================================================

def load_csv(path):

    if not path.is_file():

        raise FileNotFoundError(
            f"CSV nije pronadjen: {path}"
        )

    rows = []

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as handle:

        sample = handle.read(8192)
        handle.seek(0)

        try:

            dialect = csv.Sniffer().sniff(
                sample,
                delimiters=",;\t|"
            )

            reader = csv.reader(
                handle,
                dialect
            )

        except csv.Error:

            reader = csv.reader(
                handle,
                delimiter=","
            )

        for line_number, row in enumerate(
            reader,
            start=1
        ):

            if not row:
                continue

            if all(not item.strip() for item in row):
                continue

            if len(row) == 1:
                row = row[0].strip().split()

            if len(row) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    f"ocekivano 7 brojeva, dobijeno {len(row)}."
                )

            values = []

            try:

                for item in row:

                    value = float(item.strip())

                    if not math.isfinite(value):
                        raise ValueError

                    if not value.is_integer():
                        raise ValueError

                    values.append(int(value))

            except ValueError as exc:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "neispravna numericka vrednost."
                ) from exc

            if len(set(values)) != K:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "ponovljen broj."
                )

            if min(values) < 1 or max(values) > N:

                raise ValueError(
                    f"{path.name}, red {line_number}: "
                    "broj izvan opsega 1-39."
                )

            rows.append(sorted(values))

    if len(rows) < 100:

        raise ValueError(
            f"{path.name}: premalo kola."
        )

    return np.asarray(
        rows,
        dtype=np.int16
    )


def encode_draws(draws):

    states = np.zeros(
        (len(draws), N),
        dtype=np.float64
    )

    states[
        np.arange(len(draws))[:, None],
        draws - 1
    ] = 1.0

    if not np.all(states.sum(axis=1) == K):

        raise ArithmeticError(
            "Neispravno binarno kodiranje."
        )

    return states


# ============================================================
# 4. HRONOLOSKA PODELA
# ============================================================

def chronological_split(length):

    train_end = int(
        length * TRAIN_RATIO
    )

    validation_end = int(
        length * (
            TRAIN_RATIO + VALIDATION_RATIO
        )
    )

    if not (
        2 < train_end
        < validation_end
        < length
    ):

        raise ValueError(
            "Neispravna hronoloska podela."
        )

    return train_end, validation_end


# ============================================================
# 5. MEDJUSOBNA INFORMACIJA
#
# I(X;Y) =
#
# suma p(x,y) log[p(x,y) / (p(x)p(y))]
#
# Vrednost meri zavisnost izmedju binarnih promenljivih.
#
# Koristi se za ucenje unutrasnje strukture grafa.
# ============================================================

def mutual_information_matrix(data):

    n_samples, width = data.shape

    means = data.mean(axis=0)

    joint_11 = (
        data.T @ data
    ) / n_samples

    pi = means[:, None]
    pj = means[None, :]

    joint_10 = pi - joint_11
    joint_01 = pj - joint_11

    joint_00 = (
        1.0 - pi - pj + joint_11
    )

    result = np.zeros(
        (width, width),
        dtype=np.float64
    )

    cases = (
        (joint_11, pi * pj),
        (joint_10, pi * (1.0 - pj)),
        (joint_01, (1.0 - pi) * pj),
        (
            joint_00,
            (1.0 - pi) * (1.0 - pj)
        ),
    )

    for observed, expected in cases:

        observed = np.maximum(
            observed,
            0.0
        )

        valid = (
            (observed > 0.0)
            &
            (expected > 0.0)
        )

        result[valid] += (
            observed[valid]
            *
            np.log(
                observed[valid]
                /
                expected[valid]
            )
        )

    result = np.maximum(
        result,
        0.0
    )

    result = 0.5 * (
        result + result.T
    )

    np.fill_diagonal(
        result,
        0.0
    )

    if not np.all(np.isfinite(result)):

        raise ArithmeticError(
            "Neispravna medjusobna informacija."
        )

    return result


# ============================================================
# 6. UCENJE STRUKTURE GRAFA
#
# Ogranicena Chow-Liu konstrukcija.
#
# Formiraju se komponente bez ciklusa.
# Svaka komponenta ima najvise block_size cvorova.
#
# Cvorovi predstavljaju brojeve 1-39.
# Grane se odredjuju iz podataka.
#
# Brojevi se ne grupisu prema numerickim zonama.
# ============================================================

def learn_forest(information, block_size):

    width = information.shape[0]

    representatives = list(range(width))
    sizes = [1] * width

    adjacency = [
        [] for _ in range(width)
    ]

    def find(node):

        while representatives[node] != node:

            representatives[node] = (
                representatives[
                    representatives[node]
                ]
            )

            node = representatives[node]

        return node

    edges = []

    for i in range(width):

        for j in range(i + 1, width):

            edges.append(
                (
                    -float(information[i, j]),
                    i,
                    j
                )
            )

    edges.sort()

    for negative_score, i, j in edges:

        if -negative_score <= EPS:
            break

        first = find(i)
        second = find(j)

        if first == second:
            continue

        if sizes[first] + sizes[second] > block_size:
            continue

        if sizes[first] < sizes[second]:

            first, second = second, first

        representatives[second] = first

        sizes[first] += sizes[second]

        adjacency[i].append(j)
        adjacency[j].append(i)

    components = {}

    for node in range(width):

        root = find(node)

        components.setdefault(
            root,
            []
        ).append(node)

    forest = []

    for members in components.values():

        # Koren komponente postaje cvor sa najvecom
        # sumom informacija prema svojim susedima.

        def root_score(node):

            return (
                sum(
                    float(information[node, other])
                    for other in adjacency[node]
                ),
                -node
            )

        root = max(
            members,
            key=root_score
        )

        ordered_nodes = []
        ordered_parents = []

        queue = [(root, -1)]
        visited = set()

        while queue:

            node, parent = queue.pop(0)

            if node in visited:
                continue

            visited.add(node)

            ordered_nodes.append(node)
            ordered_parents.append(parent)

            neighbors = sorted(
                adjacency[node],
                key=lambda other: (
                    -information[node, other],
                    other
                )
            )

            for other in neighbors:

                if other not in visited:

                    queue.append(
                        (other, node)
                    )

        if len(ordered_nodes) != len(members):

            raise ArithmeticError(
                "Nepotpuna komponenta grafa."
            )

        forest.append(
            (
                tuple(ordered_nodes),
                tuple(ordered_parents)
            )
        )

    forest.sort(
        key=lambda item: min(item[0])
    )

    covered = sorted(
        node
        for nodes, _ in forest
        for node in nodes
    )

    if covered != list(range(width)):

        raise ArithmeticError(
            "Graf ne obuhvata sve brojeve."
        )

    return forest


# ============================================================
# 7. USLOVNA MEDJUSOBNA INFORMACIJA
#
# I(Y;X | Z)
#
# X = kandidat iz prethodnog kola
# Y = broj iz narednog kola
# Z = roditelj broja Y u naucenom stablu
#
# Racuna se doprinos svakog vremenskog kandidata
# nakon uzimanja u obzir unutrasnje strukture.
#
# Rezultat se izrazava kao dobitak log-verodostojnosti:
#
# n * I(Y;X | Z)
# ============================================================

def temporal_information(
    previous,
    target,
    parent_values
):

    width = previous.shape[1]

    result = np.zeros(
        width,
        dtype=np.float64
    )

    if parent_values is None:

        contexts = (
            np.ones(
                len(target),
                dtype=bool
            ),
        )

    else:

        contexts = (
            parent_values == 0,
            parent_values == 1,
        )

    for mask in contexts:

        count = int(np.sum(mask))

        if count == 0:
            continue

        inputs = previous[mask]
        outputs = target[mask]

        count_x1 = inputs.sum(axis=0)

        count_y1 = float(
            outputs.sum()
        )

        count_11 = (
            inputs.T @ outputs
        )

        count_10 = (
            count_x1 - count_11
        )

        count_01 = (
            count_y1 - count_11
        )

        count_00 = (
            count
            -
            count_x1
            -
            count_y1
            +
            count_11
        )

        cases = (
            (
                count_11,
                count_x1 * count_y1
            ),
            (
                count_10,
                count_x1 * (count - count_y1)
            ),
            (
                count_01,
                (count - count_x1) * count_y1
            ),
            (
                count_00,
                (count - count_x1)
                *
                (count - count_y1)
            ),
        )

        for observed, denominator in cases:

            valid = (
                (observed > 0.0)
                &
                (denominator > 0.0)
            )

            result[valid] += (
                observed[valid]
                *
                np.log(
                    observed[valid]
                    *
                    count
                    /
                    denominator[valid]
                )
            )

    return np.maximum(
        result,
        0.0
    )


# ============================================================
# 8. DINAMICKA BAJESOVA STRUKTURA
#
# Prethodno kolo -> naucena komponenta narednog kola.
#
# Za svaku komponentu biraju se dva konkurentska
# vremenska roditelja.
#
# Njihov doprinos se kasnije kombinuje kvantnim kolom.
#
# Vremenski smer je unapred odredjen hronologijom.
# ============================================================

def discover_graph(
    history,
    block_size,
    information=None
):

    previous = history[:-1]
    following = history[1:]

    if information is None:

        information = mutual_information_matrix(
            following
        )

    forest = learn_forest(
        information,
        block_size
    )

    graph = []

    for nodes, parents in forest:

        scores = np.zeros(
            N,
            dtype=np.float64
        )

        for node, parent in zip(
            nodes,
            parents
        ):

            if parent == -1:

                parent_values = None

            else:

                parent_values = following[:, parent]

            scores += temporal_information(
                previous,
                following[:, node],
                parent_values
            )

        ranked = np.argsort(
            -scores,
            kind="stable"
        )

        first = int(ranked[0])
        second = int(ranked[1])

        graph.append(
            GraphBlock(
                nodes=nodes,
                parents=parents,
                temporal=(first, second),
                scores=(
                    float(scores[first]),
                    float(scores[second])
                ),
            )
        )

    return graph


# ============================================================
# 9. UCENJE USLOVNIH RASPODELA
#
# CPT = Conditional Probability Table
#
# P(Y_j = 1 | temporalni roditelj, lokalni roditelj)
#
# Lokalna tabela:
#
# [struktura, cvor, vremensko stanje, lokalno stanje]
#
# Svaka tabela se uci iz odgovarajucih istorijskih
# prelaza bez nametanja normalne raspodele.
# ============================================================

def learn_conditional_tables(
    history,
    graph_block,
    shrinkage
):

    previous = history[:-1]
    following = history[1:]

    size = len(graph_block.nodes)

    tables = np.empty(
        (2, size, 2, 2),
        dtype=np.float64
    )

    for position, (node, parent) in enumerate(
        zip(
            graph_block.nodes,
            graph_block.parents
        )
    ):

        target = following[:, node]

        overall = float(
            np.mean(target)
        )

        overall = float(
            np.clip(
                overall,
                EPS,
                1.0 - EPS
            )
        )

        for local_state in (0, 1):

            if parent == -1:

                local_mask = np.ones(
                    len(target),
                    dtype=bool
                )

            else:

                local_mask = (
                    following[:, parent]
                    ==
                    local_state
                )

            local_count = int(
                np.sum(local_mask)
            )

            local_success = float(
                np.sum(target[local_mask])
            )

            local_base = (
                local_success
                +
                BASE_STRENGTH * overall
            ) / (
                local_count + BASE_STRENGTH
            )

            for structure, temporal_node in enumerate(
                graph_block.temporal
            ):

                for temporal_state in (0, 1):

                    mask = (
                        local_mask
                        &
                        (
                            previous[:, temporal_node]
                            ==
                            temporal_state
                        )
                    )

                    exposure = int(
                        np.sum(mask)
                    )

                    successes = float(
                        np.sum(target[mask])
                    )

                    probability = (
                        successes
                        +
                        shrinkage * local_base
                    ) / (
                        exposure + shrinkage
                    )

                    tables[
                        structure,
                        position,
                        temporal_state,
                        local_state
                    ] = probability

    tables = np.clip(
        tables,
        EPS,
        1.0 - EPS
    )

    if not np.all(np.isfinite(tables)):

        raise ArithmeticError(
            "Neispravne uslovne tabele."
        )

    return tables


# ============================================================
# 10. RELATIVNE TEZINE STRUKTURA
#
# Obe strukture imaju isti broj parametara.
#
# Koristi se temperaturno prilagodjena relativna
# podrska na osnovu log-verodostojnosti.
#
# Ovo je aproksimacija ponderisanja struktura.
# Ne predstavlja egzaktan posterior svih mogucih grafova.
# ============================================================

def structure_probability(
    scores,
    temperature
):

    first, second = scores

    difference = (
        second - first
    ) / temperature

    difference = float(
        np.clip(
            difference,
            -60.0,
            60.0
        )
    )

    probability_second = (
        1.0
        /
        (1.0 + math.exp(-difference))
    )

    return probability_second


def fit_graph_parameters(
    history,
    graph,
    parameters
):

    learned = []

    for block in graph:

        tables = learn_conditional_tables(
            history,
            block,
            parameters.shrinkage
        )

        probability = structure_probability(
            block.scores,
            parameters.temperature
        )

        learned.append(
            LearnedBlock(
                graph=block,
                tables=tables,
                structure_probability=probability
            )
        )

    return learned


# ============================================================
# 11. KVANTNE ROTACIJE
#
# Ry(theta)|0> =
#
# cos(theta/2)|0> + sin(theta/2)|1>
#
# theta = 2 arcsin(sqrt(p))
#
# |amplituda(1)|^2 = p
# ============================================================

def probability_angle(probability):

    probability = float(
        np.clip(
            probability,
            0.0,
            1.0
        )
    )

    return 2.0 * math.asin(
        math.sqrt(probability)
    )


# ============================================================
# 12. DVOSTRUKO KONTROLISANA Ry ROTACIJA
#
# Egzaktna dekompozicija pomocu:
#
# CRY(theta/2)
# CX
# CRY(-theta/2)
# CX
# CRY(theta/2)
#
# Aktivna je kada su obe kontrole jednake 1.
# ============================================================

def double_controlled_ry(
    circuit,
    first,
    second,
    target,
    angle
):

    if abs(angle) < 1.0e-15:
        return

    half = 0.5 * float(angle)

    circuit.cry(
        half,
        second,
        target
    )

    circuit.cx(
        first,
        second
    )

    circuit.cry(
        -half,
        second,
        target
    )

    circuit.cx(
        first,
        second
    )

    circuit.cry(
        half,
        first,
        target
    )


# ============================================================
# 13. KVANTNA BAJESOVA MREZA
#
# Qubit 0 predstavlja superpoziciju dve strukture.
#
# Qubiti 1 ... m predstavljaju cvorove komponente.
#
# Najveca komponenta sadrzi 5 brojeva.
# Najvece kvantno kolo koristi 6 qubita.
#
# Kontrolisane rotacije kodiraju naucene CPT tabele.
#
# Nisam projektovao amplitude u 7 x 39.
#
# Izlaz je zajednicka raspodela svih 2^m konfiguracija
# jedne komponente.
# ============================================================

def quantum_joint_distribution(
    learned,
    first_evidence,
    second_evidence
):

    graph = learned.graph

    size = len(graph.nodes)

    circuit = QuantumCircuit(
        size + 1
    )

    selector = 0

    # Superpozicija dve naucene strukture.

    circuit.ry(
        probability_angle(
            learned.structure_probability
        ),
        selector
    )

    node_to_qubit = {
        node: position + 1
        for position, node in enumerate(
            graph.nodes
        )
    }

    for position, (node, parent) in enumerate(
        zip(
            graph.nodes,
            graph.parents
        )
    ):

        target = node_to_qubit[node]

        # Uglovi za prvu i drugu strukturu.

        angle_00 = probability_angle(
            learned.tables[
                0,
                position,
                first_evidence,
                0
            ]
        )

        angle_10 = probability_angle(
            learned.tables[
                1,
                position,
                second_evidence,
                0
            ]
        )

        # Osnovna rotacija.

        circuit.ry(
            angle_00,
            target
        )

        # Korekcija za drugu strukturu.

        circuit.cry(
            angle_10 - angle_00,
            selector,
            target
        )

        if parent == -1:
            continue

        parent_qubit = node_to_qubit[parent]

        if parent_qubit >= target:

            raise ArithmeticError(
                "Roditelj mora prethoditi detetu."
            )

        angle_01 = probability_angle(
            learned.tables[
                0,
                position,
                first_evidence,
                1
            ]
        )

        angle_11 = probability_angle(
            learned.tables[
                1,
                position,
                second_evidence,
                1
            ]
        )

        # Korekcija lokalnog roditelja.

        circuit.cry(
            angle_01 - angle_00,
            parent_qubit,
            target
        )

        # Zajednicki uticaj selektora strukture
        # i lokalnog roditelja.

        interaction = (
            angle_11
            -
            angle_10
            -
            angle_01
            +
            angle_00
        )

        double_controlled_ry(
            circuit,
            selector,
            parent_qubit,
            target,
            interaction
        )

    # --------------------------------------------------------
    # Direktno Qiskit izvrsavanje.
    # --------------------------------------------------------

    statevector = Statevector.from_instruction(
        circuit
    )

    amplitudes = np.asarray(
        statevector.data,
        dtype=np.complex128
    )

    # Qiskit koristi little-endian indeksiranje.
    #
    # Qubit 0 je selektor strukture.
    # Parni indeksi odgovaraju prvoj strukturi.
    # Neparni indeksi odgovaraju drugoj strukturi.

    branch_zero = amplitudes[0::2]
    branch_one = amplitudes[1::2]

    # Parcijalni trag preko selektora strukture.
    #
    # Zadrzavam zajednicku raspodelu brojeva.

    probabilities = (
        np.abs(branch_zero) ** 2
        +
        np.abs(branch_one) ** 2
    )

    if not np.all(np.isfinite(probabilities)):

        raise ArithmeticError(
            "Neispravne kvantne amplitude."
        )

    if np.any(probabilities < 0.0):

        raise ArithmeticError(
            "Negativna kvantna verovatnoca."
        )

    if not np.isclose(
        probabilities.sum(),
        1.0,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Kvantna komponenta nije normalizovana."
        )

    if np.any(probabilities <= 0.0):

        raise ArithmeticError(
            "Nulta verovatnoca u pozitivnoj CPT raspodeli."
        )

    return probabilities / probabilities.sum()


# ============================================================
# 14. KONFIGURACIJE KOMPONENTE
#
# Svaka komponenta ima svoje binarne konfiguracije.
#
# Maska koristi stvarni indeks broja od 1 do 39.
# ============================================================

def configuration_data(nodes):

    size = len(nodes)

    count = 1 << size

    indices = np.arange(
        count,
        dtype=np.int64
    )

    powers = np.arange(
        size,
        dtype=np.int64
    )

    bits = (
        (
            indices[:, None]
            >>
            powers[None, :]
        )
        &
        1
    ).astype(np.int8)

    cardinalities = bits.sum(
        axis=1
    ).astype(np.int64)

    masks = []

    for row in bits:

        mask = 0

        for bit, node in zip(
            row,
            nodes
        ):

            if bit:
                mask |= 1 << int(node)

        masks.append(mask)

    return (
        bits,
        cardinalities,
        tuple(masks),
        indices
    )


# ============================================================
# 15. QISKIT KOMPILACIJA PREDIKTIVNIH FAKTORA
#
# Dva vremenska roditelja imaju ukupno
# cetiri moguca poznata stanja:
#
# 00, 01, 10, 11
#
# Za svako stanje Qiskit izvrsava kvantno kolo.
#
# Izracunate raspodele se koriste za sve istorijske
# uzorke koji imaju isto stanje roditelja.
#
# Nema ponovnog klasicnog izracunavanja predikcije.
# ============================================================

def compile_quantum_blocks(
    learned_blocks,
    verify=False
):

    compiled = []

    for learned in learned_blocks:

        graph = learned.graph

        size = len(graph.nodes)

        probabilities = np.empty(
            (4, 1 << size),
            dtype=np.float64
        )

        (
            bits,
            cardinalities,
            masks,
            local_masks
        ) = configuration_data(
            graph.nodes
        )

        for first in (0, 1):

            for second in (0, 1):

                evidence = first + 2 * second

                quantum_output = (
                    quantum_joint_distribution(
                        learned,
                        first,
                        second
                    )
                )

                probabilities[evidence] = (
                    quantum_output
                )

                if verify:

                    verify_quantum_factor(
                        learned,
                        first,
                        second,
                        bits,
                        quantum_output
                    )

        compiled.append(
            QuantumBlock(
                nodes=graph.nodes,
                temporal=graph.temporal,
                probabilities=probabilities,
                bits=bits,
                cardinalities=cardinalities,
                masks=masks,
                local_masks=local_masks,
            )
        )

    return compiled


# ============================================================
# 16. NEZAVISNA PROVERA KVANTNOG FAKTORA
#
# Provera koristi analiticku faktorizaciju Bajesove mreze.
#
# Analiticka vrednost sluzi samo za kontrolu.
# Predikcija dolazi iz Qiskit amplituda.
# ============================================================

def verify_quantum_factor(
    learned,
    first,
    second,
    bits,
    quantum_output
):

    graph = learned.graph

    positions = {
        node: i
        for i, node in enumerate(
            graph.nodes
        )
    }

    total = np.zeros(
        len(bits),
        dtype=np.float64
    )

    structure_weights = (
        1.0 - learned.structure_probability,
        learned.structure_probability,
    )

    temporal_states = (
        first,
        second
    )

    for structure in (0, 1):

        branch = np.ones(
            len(bits),
            dtype=np.float64
        )

        for position, parent in enumerate(
            graph.parents
        ):

            if parent == -1:

                context = np.zeros(
                    len(bits),
                    dtype=np.int64
                )

            else:

                context = bits[
                    :,
                    positions[parent]
                ].astype(np.int64)

            p = learned.tables[
                structure,
                position,
                temporal_states[structure],
                context
            ]

            branch *= np.where(
                bits[:, position] == 1,
                p,
                1.0 - p
            )

        total += (
            structure_weights[structure]
            *
            branch
        )

    if not np.allclose(
        total,
        quantum_output,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Qiskit faktor se razlikuje od CPT faktorizacije."
        )


# ============================================================
# 17. KVANTNO ZAKLJUCIVANJE ZA POZNATO PRETHODNO KOLO
# ============================================================

def factor_evidence(
    block,
    previous_draws
):

    first, second = block.temporal

    return (
        previous_draws[:, first].astype(np.int64)
        +
        2 * previous_draws[:, second].astype(np.int64)
    )


def factor_probabilities(
    blocks,
    previous_draws
):

    factors = []

    for block in blocks:

        evidence = factor_evidence(
            block,
            previous_draws
        )

        factors.append(
            block.probabilities[evidence]
        )

    return factors


# ============================================================
# 18. EGZAKTNA NORMALIZACIJA SEDMORKI
#
# Za komponentu b:
#
# G_b(z) = suma P_b(x) * z^broj_izabranih
#
# Z7 = koeficijent uz z^7 u proizvodu svih G_b(z).
#
# Raspodela sedmorki:
#
# P7(x) = proizvod P_b(x_b) / Z7
#
# Racunanje se vrsi konvolucijom polinoma.
# ============================================================

def cardinality_partition(
    blocks,
    factors,
    selected=K
):

    batch = factors[0].shape[0]

    polynomial = np.zeros(
        (batch, selected + 1),
        dtype=np.float64
    )

    polynomial[:, 0] = 1.0

    for block, factor in zip(
        blocks,
        factors
    ):

        size = len(block.nodes)

        group = np.zeros(
            (batch, size + 1),
            dtype=np.float64
        )

        for count in range(size + 1):

            mask = (
                block.cardinalities == count
            )

            group[:, count] = (
                factor[:, mask].sum(axis=1)
            )

        if not np.allclose(
            group.sum(axis=1),
            1.0,
            atol=TOL,
            rtol=0.0
        ):

            raise ArithmeticError(
                "Faktor kardinalnosti nije normalizovan."
            )

        updated = np.zeros_like(
            polynomial
        )

        for count in range(
            min(size, selected) + 1
        ):

            updated[:, count:] += (
                polynomial[:, :selected + 1 - count]
                *
                group[:, count, None]
            )

        polynomial = updated

    partition = polynomial[:, selected]

    if np.any(partition <= 0.0):

        raise ArithmeticError(
            "Nulta particiona funkcija."
        )

    if np.any(partition > 1.0 + TOL):

        raise ArithmeticError(
            "Particiona funkcija je veca od 1."
        )

    if not np.all(np.isfinite(partition)):

        raise ArithmeticError(
            "Neispravna particiona funkcija."
        )

    return partition


# ============================================================
# 19. LOG-VEROVATNOCA STVARNIH KOMBINACIJA
# ============================================================

def observed_log_probability(
    blocks,
    factors,
    actual,
    selected=K
):

    batch = len(actual)

    if not np.all(
        actual.sum(axis=1) == selected
    ):

        raise ValueError(
            "Neispravna kardinalnost ciljne kombinacije."
        )

    log_raw = np.zeros(
        batch,
        dtype=np.float64
    )

    rows = np.arange(batch)

    for block, factor in zip(
        blocks,
        factors
    ):

        local = actual[
            :,
            list(block.nodes)
        ].astype(np.int64)

        powers = (
            1 << np.arange(
                len(block.nodes),
                dtype=np.int64
            )
        )

        configuration = local @ powers

        chosen = factor[
            rows,
            configuration
        ]

        if np.any(chosen <= 0.0):

            raise ArithmeticError(
                "Stvarna konfiguracija ima nultu verovatnocu."
            )

        log_raw += np.log(chosen)

    partition = cardinality_partition(
        blocks,
        factors,
        selected
    )

    log_probability = (
        log_raw - np.log(partition)
    )

    if not np.all(np.isfinite(log_probability)):

        raise ArithmeticError(
            "Neispravna log-verovatnoca."
        )

    if np.any(log_probability > TOL):

        raise ArithmeticError(
            "Normalizovana verovatnoca je veca od 1."
        )

    return log_probability


def negative_log_likelihood(
    blocks,
    factors,
    actual
):

    return float(
        -np.mean(
            observed_log_probability(
                blocks,
                factors,
                actual
            )
        )
    )


# ============================================================
# 20. MASKE KOMBINACIJA
# ============================================================

def mask_to_numbers(mask):

    result = []

    while mask:

        lowest = mask & -mask

        result.append(
            lowest.bit_length()
        )

        mask ^= lowest

    return tuple(result)


def first_forbidden_run(
    mask,
    max_run=MAX_RUN
):

    intersection = mask

    for shift in range(
        1,
        max_run + 1
    ):

        intersection &= (
            mask >> shift
        )

    if intersection == 0:
        return 0

    first = intersection & -intersection

    return (
        ((1 << (max_run + 1)) - 1)
        *
        first
    )


def validate_prediction(numbers):

    if len(numbers) != K:

        raise ArithmeticError(
            "NEXT nema sedam brojeva."
        )

    if len(set(numbers)) != K:

        raise ArithmeticError(
            "NEXT ima ponovljene brojeve."
        )

    if min(numbers) < 1 or max(numbers) > N:

        raise ArithmeticError(
            "NEXT je izvan opsega 1-39."
        )

    mask = sum(
        1 << (number - 1)
        for number in numbers
    )

    if first_forbidden_run(mask):

        raise ArithmeticError(
            "NEXT sadrzi vise od cetiri uzastopna broja."
        )


# ============================================================
# 21. PRIPREMA FAKTORA ZA MAP OPTIMIZACIJU
#
# Konfiguracije iste kardinalnosti sortiraju se
# prema zajednickoj kvantnoj verovatnoci.
# ============================================================

def prepare_factor_options(
    blocks,
    single_factors,
    selected=K
):

    prepared = []

    for block, probabilities in zip(
        blocks,
        single_factors
    ):

        groups = [
            []
            for _ in range(
                min(len(block.nodes), selected) + 1
            )
        ]

        for index, probability in enumerate(
            probabilities
        ):

            count = int(
                block.cardinalities[index]
            )

            if count > selected:
                continue

            if probability <= 0.0:

                raise ArithmeticError(
                    "Neispravna MAP verovatnoca."
                )

            groups[count].append(
                (
                    math.log(float(probability)),
                    int(block.masks[index])
                )
            )

        for group in groups:

            group.sort(
                key=lambda item: (
                    -item[0],
                    item[1]
                )
            )

        prepared.append(groups)

    return prepared


# ============================================================
# 22. EGZAKTNI FAKTORSKI MAP
#
# Za zadatu zabranu pojedinacnih brojeva nalazi se
# najverovatnija kombinacija trazene kardinalnosti.
#
# Komponente mogu sadrzati potpuno razdvojene
# numericke vrednosti.
#
# Maksimizacija se vrsi preko naucenih faktora grafa.
# ============================================================

def unrestricted_factor_map(
    prepared,
    forbidden,
    selected=K
):

    scores = [
        -math.inf
    ] * (selected + 1)

    masks = [0] * (selected + 1)

    scores[0] = 0.0

    for groups in prepared:

        options = []

        for count, group in enumerate(groups):

            for value, mask in group:

                if mask & forbidden:
                    continue

                options.append(
                    (
                        count,
                        value,
                        mask
                    )
                )

                # Prva dozvoljena konfiguracija
                # ima najveci rezultat za ovu kardinalnost.

                break

        new_scores = [
            -math.inf
        ] * (selected + 1)

        new_masks = [0] * (selected + 1)

        for used in range(selected + 1):

            if not math.isfinite(scores[used]):
                continue

            for count, value, mask in options:

                total = used + count

                if total > selected:
                    continue

                candidate_score = (
                    scores[used] + value
                )

                candidate_mask = (
                    masks[used] | mask
                )

                if (
                    candidate_score > new_scores[total]
                    or (
                        candidate_score == new_scores[total]
                        and candidate_mask < new_masks[total]
                    )
                ):

                    new_scores[total] = candidate_score
                    new_masks[total] = candidate_mask

        scores = new_scores
        masks = new_masks

    return scores[selected], masks[selected]


# ============================================================
# 23. EGZAKTNI MAP SA OGRANICENJEM UZASTOPNIH BROJEVA
#
# Branch-and-bound.
#
# Ako trenutni maksimum sadrzi pet uzastopnih brojeva,
# svaka dozvoljena kombinacija mora izostaviti barem
# jedan broj iz tog niza.
#
# Formiraju se odgovarajuce grane pretrage.
#
# Prioritet ima grana sa najvecom gornjom granicom.
# Prvi dozvoljeni maksimum je globalni maksimum.
#
# Nema naknadnog popravljanja kombinacije.
# ============================================================

def exact_factor_map(
    blocks,
    single_factors,
    selected=K,
    max_run=MAX_RUN
):

    prepared = prepare_factor_options(
        blocks,
        single_factors,
        selected
    )

    initial_score, initial_mask = (
        unrestricted_factor_map(
            prepared,
            forbidden=0,
            selected=selected
        )
    )

    if not math.isfinite(initial_score):

        raise ArithmeticError(
            "Nije pronadjen pocetni MAP maksimum."
        )

    queue = [
        (
            -initial_score,
            0,
            initial_mask
        )
    ]

    visited = {0}

    while queue:

        negative_score, forbidden, mask = (
            heapq.heappop(queue)
        )

        conflict = first_forbidden_run(
            mask,
            max_run
        )

        if conflict == 0:

            if mask.bit_count() != selected:

                raise ArithmeticError(
                    "MAP ima pogresnu kardinalnost."
                )

            return mask, -negative_score

        while conflict:

            bit = conflict & -conflict

            conflict ^= bit

            child_forbidden = (
                forbidden | bit
            )

            if child_forbidden in visited:
                continue

            visited.add(child_forbidden)

            score, candidate = (
                unrestricted_factor_map(
                    prepared,
                    child_forbidden,
                    selected
                )
            )

            if math.isfinite(score):

                heapq.heappush(
                    queue,
                    (
                        -score,
                        child_forbidden,
                        candidate
                    )
                )

    raise ArithmeticError(
        "Ne postoji dozvoljena MAP kombinacija."
    )


# ============================================================
# 24. PROSECAN BROJ POGODAKA
#
# Za svako ocenjivano kolo koristi se isti egzaktni
# dekoder kao za konacni NEXT.
# ============================================================

def mean_hits(
    blocks,
    factors,
    actual
):

    total_hits = 0

    for row in range(len(actual)):

        single = [
            factor[row]
            for factor in factors
        ]

        mask, _ = exact_factor_map(
            blocks,
            single
        )

        actual_mask = 0

        for number in np.flatnonzero(
            actual[row]
        ):

            actual_mask |= (
                1 << int(number)
            )

        total_hits += (
            mask & actual_mask
        ).bit_count()

    return total_hits / len(actual)


# ============================================================
# 25. HRONOLOSKA VALIDACIJA
#
# Struktura, vremenski roditelji i uslovne raspodele
# uce se samo iz treninga.
#
# Validacija bira:
#
# - maksimalnu velicinu komponente
# - jacinu objedinjavanja uslovnih raspodela
# - temperaturu ponderisanja struktura
#
# Kriterijum je NLL cele stvarne sedmorke.
# ============================================================

def select_parameters(
    states,
    train_end,
    validation_end
):

    training = states[:train_end]

    previous = states[
        train_end - 1:
        validation_end - 1
    ]

    actual = states[
        train_end:
        validation_end
    ]

    information = mutual_information_matrix(
        training[1:]
    )

    best_loss = math.inf
    best_parameters = None
    best_blocks = None
    best_factors = None

    for block_size in BLOCK_GRID:

        graph = discover_graph(
            training,
            block_size,
            information
        )

        for shrinkage in SHRINKAGE_GRID:

            for temperature in TEMPERATURE_GRID:

                parameters = Parameters(
                    block_size=block_size,
                    shrinkage=shrinkage,
                    temperature=temperature
                )

                learned = fit_graph_parameters(
                    training,
                    graph,
                    parameters
                )

                blocks = compile_quantum_blocks(
                    learned
                )

                factors = factor_probabilities(
                    blocks,
                    previous
                )

                loss = negative_log_likelihood(
                    blocks,
                    factors,
                    actual
                )

                if DETAILS:

                    print(
                        f"Blok {block_size} | "
                        f"S {shrinkage:.1f} | "
                        f"T {temperature:.1f} | "
                        f"NLL {loss:.8f}"
                    )

                if loss < best_loss:

                    best_loss = loss
                    best_parameters = parameters
                    best_blocks = blocks
                    best_factors = factors

    if best_parameters is None:

        raise ArithmeticError(
            "Validacija nije pronasla parametre."
        )

    hits = mean_hits(
        best_blocks,
        best_factors,
        actual
    )

    return (
        best_parameters,
        best_loss,
        hits
    )


# ============================================================
# 26. UCENJE KOMPLETNOG MODELA
# ============================================================

def fit_quantum_model(
    history,
    parameters,
    verify=False
):

    graph = discover_graph(
        history,
        parameters.block_size
    )

    learned = fit_graph_parameters(
        history,
        graph,
        parameters
    )

    compiled = compile_quantum_blocks(
        learned,
        verify=verify
    )

    return graph, compiled


# ============================================================
# 27. NEZAVISNI HRONOLOSKI TEST
#
# Parametri su vec odabrani validacijom.
#
# Graf se ponovo uci na treningu i validaciji.
# Test rezultati ne menjaju izabrane parametre.
# ============================================================

def evaluate_test(
    states,
    validation_end,
    parameters
):

    training = states[:validation_end]

    _, blocks = fit_quantum_model(
        training,
        parameters
    )

    previous = states[
        validation_end - 1:
        -1
    ]

    actual = states[
        validation_end:
    ]

    factors = factor_probabilities(
        blocks,
        previous
    )

    loss = negative_log_likelihood(
        blocks,
        factors,
        actual
    )

    hits = mean_hits(
        blocks,
        factors,
        actual
    )

    return loss, hits


# ============================================================
# 28. TACNE MARGINALNE VEROVATNOCE U RASPODELI SEDMORKI
#
# Koriste se za proveru normalizacije i poredjenje CSV-a.
#
# Ne koriste se za rangiranje i izbor NEXT kombinacije.
# ============================================================

def conditional_marginals(
    blocks,
    single_factors,
    selected=K,
    width=N
):

    count_blocks = len(blocks)

    polynomials = []

    for block, factor in zip(
        blocks,
        single_factors
    ):

        coefficients = np.bincount(
            block.cardinalities,
            weights=factor,
            minlength=len(block.nodes) + 1
        )

        polynomials.append(coefficients)

    prefix = [
        np.asarray([1.0])
    ]

    for polynomial in polynomials:

        prefix.append(
            np.convolve(
                prefix[-1],
                polynomial
            )[:selected + 1]
        )

    suffix = [
        None
    ] * (count_blocks + 1)

    suffix[count_blocks] = np.asarray(
        [1.0]
    )

    for i in range(
        count_blocks - 1,
        -1,
        -1
    ):

        suffix[i] = np.convolve(
            polynomials[i],
            suffix[i + 1]
        )[:selected + 1]

    partition = float(
        prefix[-1][selected]
    )

    if partition <= 0.0:

        raise ArithmeticError(
            "Neispravna marginalna normalizacija."
        )

    marginals = np.zeros(
        width,
        dtype=np.float64
    )

    for i, (block, factor) in enumerate(
        zip(
            blocks,
            single_factors
        )
    ):

        outside = np.convolve(
            prefix[i],
            suffix[i + 1]
        )[:selected + 1]

        for index, probability in enumerate(
            factor
        ):

            local_count = int(
                block.cardinalities[index]
            )

            remaining = selected - local_count

            if remaining < 0:
                continue

            if remaining >= len(outside):
                continue

            weight = (
                float(probability)
                *
                float(outside[remaining])
                /
                partition
            )

            for position, node in enumerate(
                block.nodes
            ):

                if block.bits[index, position]:

                    marginals[node] += weight

    if not np.isclose(
        marginals.sum(),
        selected,
        atol=1.0e-8,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Zbir marginalnih verovatnoca nije jednak kardinalnosti."
        )

    if (
        np.min(marginals) < -TOL
        or np.max(marginals) > 1.0 + TOL
    ):

        raise ArithmeticError(
            "Marginalna verovatnoca izvan granica."
        )

    return marginals


# ============================================================
# 29. PROVERA MAKSIMUMA I NORMALIZACIJE
#
# Deterministicki smanjeni primer.
#
# Nekontinualne komponente:
#
# (1, 4, 7)
# (2, 5, 8)
# (3, 6, 9)
#
# Iscrpna pretraga svih kombinacija.
# Nema slucajnog generisanja.
# ============================================================

def verify_exact_decoder():

    node_groups = (
        (0, 3, 6),
        (1, 4, 7),
        (2, 5, 8),
    )

    selected = 5
    width = 9

    blocks = []
    single = []

    for i, nodes in enumerate(
        node_groups
    ):

        (
            bits,
            cardinalities,
            masks,
            local_masks
        ) = configuration_data(
            nodes
        )

        values = np.asarray(
            [
                1.0 + (
                    (j + 2) * (i + 3)
                ) % 13
                for j in range(8)
            ],
            dtype=np.float64
        )

        values /= values.sum()

        blocks.append(
            QuantumBlock(
                nodes=nodes,
                temporal=(0, 1),
                probabilities=np.tile(
                    values,
                    (4, 1)
                ),
                bits=bits,
                cardinalities=cardinalities,
                masks=masks,
                local_masks=local_masks
            )
        )

        single.append(values)

    factors = [
        factor[None, :]
        for factor in single
    ]

    calculated_partition = float(
        cardinality_partition(
            blocks,
            factors,
            selected
        )[0]
    )

    exhaustive_partition = 0.0

    exhaustive_marginals = np.zeros(
        width,
        dtype=np.float64
    )

    exhaustive_scores = {}

    for indices in combinations(
        range(width),
        selected
    ):

        mask = sum(
            1 << index
            for index in indices
        )

        probability = 1.0

        for block, factor in zip(
            blocks,
            single
        ):

            configuration = 0

            for position, node in enumerate(
                block.nodes
            ):

                if mask & (1 << node):

                    configuration |= (
                        1 << position
                    )

            probability *= float(
                factor[configuration]
            )

        exhaustive_partition += probability

        exhaustive_scores[mask] = math.log(
            probability
        )

        for index in indices:

            exhaustive_marginals[index] += (
                probability
            )

    exhaustive_marginals /= (
        exhaustive_partition
    )

    if not math.isclose(
        calculated_partition,
        exhaustive_partition,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Provera particione funkcije nije prosla."
        )

    calculated_marginals = conditional_marginals(
        blocks,
        single,
        selected=selected,
        width=width
    )

    if not np.allclose(
        calculated_marginals,
        exhaustive_marginals,
        atol=TOL,
        rtol=0.0
    ):

        raise ArithmeticError(
            "Provera marginalnih raspodela nije prosla."
        )

    for max_run in (1, 2, 3, 4, 5):

        allowed = {
            mask: score
            for mask, score in exhaustive_scores.items()
            if first_forbidden_run(
                mask,
                max_run
            ) == 0
        }

        if not allowed:
            continue

        expected = max(
            allowed.values()
        )

        mask, score = exact_factor_map(
            blocks,
            single,
            selected=selected,
            max_run=max_run
        )

        if mask not in allowed:

            raise ArithmeticError(
                "Dekoder je vratio nedozvoljenu konfiguraciju."
            )

        if not math.isclose(
            score,
            expected,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "MAP maksimum se razlikuje od iscrpne pretrage."
            )

        if not math.isclose(
            allowed[mask],
            expected,
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "MAP rekonstrukcija nije optimalna."
            )

    # Provera kardinalnosti nula i pune kardinalnosti.

    for boundary in (0, width):

        partition = cardinality_partition(
            blocks,
            factors,
            boundary
        )[0]

        expected = 1.0

        for factor in single:

            if boundary == 0:

                expected *= factor[0]

            else:

                expected *= factor[-1]

        if not math.isclose(
            float(partition),
            float(expected),
            abs_tol=TOL,
            rel_tol=0.0
        ):

            raise ArithmeticError(
                "Granicna kardinalnost nije ispravna."
            )


# ============================================================
# 30. PROVERA KONTROLISANIH KVANTNIH ROTACIJA
# ============================================================

def verify_controlled_rotations():

    angle = 1.137

    for first in (0, 1):

        for second in (0, 1):

            circuit = QuantumCircuit(3)

            if first:
                circuit.x(0)

            if second:
                circuit.x(1)

            double_controlled_ry(
                circuit,
                0,
                1,
                2,
                angle
            )

            state = Statevector.from_instruction(
                circuit
            )

            probabilities = state.probabilities()

            expected = np.zeros(
                8,
                dtype=np.float64
            )

            base = first + 2 * second

            if first and second:

                expected[base] = (
                    math.cos(angle / 2.0) ** 2
                )

                expected[base + 4] = (
                    math.sin(angle / 2.0) ** 2
                )

            else:

                expected[base] = 1.0

            if not np.allclose(
                probabilities,
                expected,
                atol=TOL,
                rtol=0.0
            ):

                raise ArithmeticError(
                    "Dvostruko kontrolisana rotacija nije ispravna."
                )


# ============================================================
# 31. ZAVRSNI NEXT NA CELOJ ISTORIJI
# ============================================================

def final_next(
    states,
    parameters
):

    graph, blocks = fit_quantum_model(
        states,
        parameters,
        verify=True
    )

    # Poslednje poznato kolo predstavlja evidenciju
    # za naredno nepoznato kolo.

    factors = factor_probabilities(
        blocks,
        states[-1:]
    )

    single = [
        factor[0]
        for factor in factors
    ]

    mask, raw_score = exact_factor_map(
        blocks,
        single
    )

    prediction = mask_to_numbers(
        mask
    )

    validate_prediction(
        prediction
    )

    partition = float(
        cardinality_partition(
            blocks,
            factors
        )[0]
    )

    log_probability = (
        raw_score
        -
        math.log(partition)
    )

    if not math.isfinite(log_probability):

        raise ArithmeticError(
            "Neispravna NEXT log-verovatnoca."
        )

    if log_probability > TOL:

        raise ArithmeticError(
            "NEXT verovatnoca prelazi 1."
        )

    # Nezavisna rekonstrukcija verovatnoce
    # izabrane kombinacije.

    binary = np.zeros(
        (1, N),
        dtype=np.float64
    )

    binary[
        0,
        np.asarray(prediction, dtype=np.int64) - 1
    ] = 1.0

    reconstructed = float(
        observed_log_probability(
            blocks,
            factors,
            binary
        )[0]
    )

    if not math.isclose(
        reconstructed,
        log_probability,
        abs_tol=TOL,
        rel_tol=0.0
    ):

        raise ArithmeticError(
            "Neispravna rekonstrukcija NEXT verovatnoce."
        )

    marginals = conditional_marginals(
        blocks,
        single
    )

    signature = tuple(
        (
            block.nodes,
            block.parents,
            block.temporal
        )
        for block in graph
    )

    if DETAILS:

        print()
        print("Naucena dinamicka Bajesova mreza")

        for i, block in enumerate(
            graph,
            start=1
        ):

            nodes = tuple(
                node + 1
                for node in block.nodes
            )

            temporal = tuple(
                node + 1
                for node in block.temporal
            )

            print(
                f"Komponenta {i:02d} | "
                f"Cvorovi {nodes} | "
                f"Vremenski roditelji {temporal}"
            )

        print(
            f"Broj komponenti: {len(graph)}"
        )

        print(
            f"Zavrsni istorijski prelazi: "
            f"{len(states) - 1}"
        )

        print(
            f"Z7: {partition:.12f}"
        )

        print(
            f"NEXT log P: {log_probability:.10f}"
        )

        print(
            f"NEXT P: {math.exp(log_probability):.12e}"
        )

    return (
        prediction,
        log_probability,
        marginals,
        signature
    )


# ============================================================
# 32. OBRADA JEDNOG CSV-a
# ============================================================

def process_file(path):

    draws = load_csv(
        path
    )

    states = encode_draws(
        draws
    )

    train_end, validation_end = (
        chronological_split(
            len(states)
        )
    )

    (
        parameters,
        validation_loss,
        validation_hits
    ) = select_parameters(
        states,
        train_end,
        validation_end
    )

    test_loss, test_hits = evaluate_test(
        states,
        validation_end,
        parameters
    )

    (
        prediction,
        log_probability,
        marginals,
        signature
    ) = final_next(
        states,
        parameters
    )

    if DETAILS:

        print()
        print(f"CSV: {path.name}")

        print(
            f"Ukupno kola: {len(states)}"
        )

        print(
            f"Trening: {train_end}"
        )

        print(
            f"Validacija: "
            f"{validation_end - train_end}"
        )

        print(
            f"Test: "
            f"{len(states) - validation_end}"
        )

        print(
            f"Maksimalna komponenta: "
            f"{parameters.block_size}"
        )

        print(
            f"Objedinjavanje: "
            f"{parameters.shrinkage:.2f}"
        )

        print(
            f"Temperatura: "
            f"{parameters.temperature:.2f}"
        )

    return Result(
        filename=path.name,
        parameters=parameters,
        validation_loss=validation_loss,
        validation_hits=validation_hits,
        test_loss=test_loss,
        test_hits=test_hits,
        prediction=prediction,
        log_probability=log_probability,
        marginals=marginals,
        graph_signature=signature
    )


# ============================================================
# 33. PROVERA ISTIH NEXT KOMBINACIJA
#
# Proverava se struktura grafa i razlika naucene
# uslovne raspodele sedmorki.
#
# Rezultati se ne menjaju vestacki.
# ============================================================

def check_duplicate_predictions(results):

    for first, second in combinations(
        results,
        2
    ):

        if first.prediction != second.prediction:
            continue

        same_graph = (
            first.graph_signature
            ==
            second.graph_signature
        )

        marginal_difference = float(
            np.max(
                np.abs(
                    first.marginals
                    -
                    second.marginals
                )
            )
        )

        print()
        print("PROVERA ISTOG NEXT REZULTATA")
        print(first.filename)
        print(second.filename)

        if (
            same_graph
            and marginal_difference <= TOL
        ):

            print(
                "Upozorenje: isti graf i gotovo iste marginalne raspodele."
            )

        elif same_graph:

            print(
                "Isti graf, razlicite marginalne raspodele."
            )

        else:

            print(
                "Razliciti grafovi imaju isti NEXT maksimum."
            )

        if DETAILS:

            print(
                f"Razlika marginalnih raspodela: "
                f"{marginal_difference:.12e}"
            )


# ============================================================
# 34. KRATAK ISPIS
# ============================================================

def print_result(result):

    formatted = " ".join(
        f"{number:02d}"
        for number in result.prediction
    )

    print()
    print(result.filename)

    print(
        f"VALIDACIJA | "
        f"NLL {result.validation_loss:.6f} | "
        f"Pogodaka {result.validation_hits:.4f}"
    )

    print(
        f"TEST       | "
        f"NLL {result.test_loss:.6f} | "
        f"Pogodaka {result.test_hits:.4f}"
    )

    print(
        f"NEXT       | {formatted}"
    )


# ============================================================
# 35. MAIN
# ============================================================

def main():

    print("=" * 66)
    print("Quantum Bayesian Causal Structure V1")
    print("Dynamic Bayesian Network | Conditional Mutual Information")
    print("Qiskit Controlled Rotations | Exact Factorized MAP")
    print("=" * 66)

    # Ugradjene provere.

    verify_controlled_rotations()

    verify_exact_decoder()

    if DETAILS:

        print("Kontrolisane kvantne rotacije: OK")
        print("Egzaktna normalizacija: OK")
        print("Egzaktni MAP maksimum: OK")
        print("Marginalne raspodele: OK")

    results = []

    for path in FILES:

        result = process_file(
            path
        )

        results.append(
            result
        )

        print_result(
            result
        )

    check_duplicate_predictions(
        results
    )

    print()
    print("=" * 66)


if __name__ == "__main__":

    main()



"""
==================================================================
Quantum Bayesian Causal Structure V1
Dynamic Bayesian Network | Conditional Mutual Information
Qiskit Controlled Rotations | Exact Factorized MAP
==================================================================

loto7_4736_k99.csv
VALIDACIJA | NLL 16.585210 | Pogodaka 1.3521
TEST       | NLL 16.625392 | Pogodaka 1.2785
NEXT       | 02 08 18 23 24 32 33

loto7_4736_k99_loto_2990.csv
VALIDACIJA | NLL 16.620326 | Pogodaka 1.2835
TEST       | NLL 16.616430 | Pogodaka 1.2383
NEXT       | 07 08 09 24 25 26 34

loto7_4736_k99_loto_plus_1746.csv
VALIDACIJA | NLL 16.663861 | Pogodaka 1.2977
TEST       | NLL 16.672374 | Pogodaka 1.3397
NEXT       | 02 11 18 23 27 29 32

==================================================================
"""



"""
Učenje strukture dinamičke Bajesove mreže.
- Otkrivam uslovne zavisnosti između brojeva prethodnih i narednih kola.
- Učim koje istorijske veze imaju dodatnu prediktivnu vrednost.
- Qiskit kontrolisanim rotacijama kodira naučene uslovne verovatnoće u amplitude.
- Kvantnim zaključivanjem formiram raspodelu za NEXT.
Posebnost metode je što model sam otkriva strukturu mreže. Otkrivene zavisnosti ne tumačim automatski kao uzročnost.


V1 koristi dinamičku Bajesovu mrežu sa učenjem strukture grafa i kvantnim zaključivanjem.
- Struktura mreže uči se pomoću međusobne i uslovne međusobne informacije.
- Za svaku naučenu grupu brojeva razmatraju se dve konkurentske vremenske veze.
- Qiskit priprema superpoziciju struktura i kontrolisanim rotacijama formira zajedničke amplitude.
- Dekoder koristi faktorizaciju Bajesove mreže i egzaktno traži maksimum raspodele sedmorki.
- Završno učenje koristi sve istorijske prelaze svakog CSV-a zasebno.
Bez prethodnog interferometra i bez projekcije amplituda u 7 x 39.


Qiskit izvršava kontrolisane rotacije, priprema zajedničke amplitude naučenih komponenti i iz njih formira prediktivne raspodele koje direktno ulaze u NEXT.

Klasično: otkrivanje strukture grafa, procena uslovnih tabela, hronološka validacija i egzaktna optimizacija sedmorke.

Matematički sam pregledao kontrolisane rotacije, faktorizaciju, normalizaciju i izbor maksimuma. Ugrađene provere obuhvataju i poređenje sa iscrpnom pretragom na smanjenom prostoru.
"""
