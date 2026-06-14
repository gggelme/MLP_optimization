import random


class MLPChromosome_genotype:
    def __init__(self, hidden_layer_sizes=None, binary_representation=None, layers_switch=None, n_features=0, feature_mask=None):
        if hidden_layer_sizes is not None and binary_representation is None:
            self.binary_representation = self._encode(hidden_layer_sizes, layers_switch, feature_mask)
        elif hidden_layer_sizes is None and binary_representation is not None:
            self.binary_representation = binary_representation

        self.fitness = None
        self.n_features = n_features

    def _encode(self, hidden_layer_sizes, layers_switch=None, feature_mask=None):
        if layers_switch is None:
            layers_switch = ["1", "1"]

        n_1, n_2, n_3 = hidden_layer_sizes
        bin_1 = format(n_1 - 1, "07b")
        bin_2 = format(n_2 - 1, "07b")
        bin_3 = format(n_3 - 1, "07b")

        a2 = layers_switch[0]
        a3 = layers_switch[1]
        chromosome = bin_1 + a2 + bin_2 + a3 + bin_3

        if feature_mask is not None:
            bin_f = "".join(str(b) for b in feature_mask)
            chromosome = bin_f + chromosome

        return chromosome

    def decode(self):
        chromosome = self.binary_representation
        base = self.n_features

        layer1_bits = chromosome[base:base+7]
        h1 = int(layer1_bits, 2) + 1

        a2 = chromosome[base+7]
        h2 = int(chromosome[base+8:base+15], 2) + 1 if a2 == "1" else None

        a3 = chromosome[base+15]
        h3 = int(chromosome[base+16:base+23], 2) + 1 if a3 == "1" else None

        selected_features = chromosome[0:base]
        return (h1, h2, h3), selected_features

    def mutate(self, pm=0.01):
        chromosome = list(self.binary_representation)
        for i in range(len(chromosome)):
            if random.random() < pm:
                chromosome[i] = "1" if chromosome[i] == "0" else "0"
        self.binary_representation = "".join(chromosome)
        self.fix()

    def fix(self):
        if self.n_features == 0:
            return
        chromosome = list(self.binary_representation)
        features_cod = chromosome[0:self.n_features]
        if features_cod.count("1") == 0:
            random_idx = random.randint(0, self.n_features - 1)
            chromosome[random_idx] = "1"
            self.binary_representation = "".join(chromosome)

    def __repr__(self):
        return f"Chromosome({self.binary_representation})"

    def __len__(self):
        return len(self.binary_representation)
