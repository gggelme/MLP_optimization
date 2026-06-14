import random
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from encoding.mlp_chromosome import MLPChromosome_genotype


class genetic_algorithm:
    def __init__(self, model_selection, model_cross, model_init, n_features=0):
        if model_selection == "ranking":
            self.f_selection = self._ranking
        elif model_selection == "tournament":
            self.f_selection = self._tournament
        else:
            raise ValueError("no")

        if model_cross == "unique":
            self.f_cross = self._unique_cross

        if model_init == "random":
            self.f_init = self._random_init

        self.population = []
        self.n_features = n_features
        self.generational_fitness = {
            "best": [],
            "avg": []
        }

    def run(self, n_init, p_cross, p_mutate, X_train, y_train, max_iters, beta, alpha=0):
        self.alpha = 1 - beta
        self.beta = beta
        self.gamma = 0

        if self.n_features:
            self.beta = beta
            self.apha = alpha
            self.gamma = 1 - self.alpha - self.beta

        self.population = self.f_init(n_init)

        for chromosome in self.population:
            chromosome.fitness = self.fitness(chromosome, X_train, y_train)

        for generation in range(max_iters):
            best_chromosome = max(self.population, key=lambda chromosome: chromosome.fitness)
            new_population = [best_chromosome]

            while len(new_population) < len(self.population):
                parent_1 = self.f_selection()
                parent_2 = self.f_selection()

                if random.random() < p_cross:
                    child_1, child_2 = self.f_cross(parent_1, parent_2)
                else:
                    child_1 = MLPChromosome_genotype(binary_representation=parent_1.binary_representation, n_features=self.n_features)
                    child_2 = MLPChromosome_genotype(binary_representation=parent_2.binary_representation, n_features=self.n_features)

                child_1.mutate(pm=p_mutate)
                child_2.mutate(pm=p_mutate)

                child_1.fix()
                child_2.fix()

                child_1.fitness = self.fitness(child_1, X_train, y_train)

                new_population.append(child_1)
                if len(new_population) < len(self.population):
                    child_2.fitness = self.fitness(child_2, X_train, y_train)
                    new_population.append(child_2)

            gen_fitness = [chromosome.fitness for chromosome in new_population]
            avg_fitness = np.mean(gen_fitness)
            max_fitness = np.max(gen_fitness)
            self.generational_fitness["best"].append(max_fitness)
            self.generational_fitness["avg"].append(avg_fitness)
            self.population = new_population

        best_chromosome = max(self.population, key=lambda chromosome: chromosome.fitness)
        return best_chromosome

    def fitness(self, chromosome, X_train, y_train, max_params=35203):
        layers, selected_features = chromosome.decode()

        hidden_layers = tuple(layer for layer in layers if layer is not None)

        model = MLPClassifier(hidden_layer_sizes=hidden_layers, max_iter=300, early_stopping=True, random_state=42, n_iter_no_change=10, validation_fraction=0.1)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")

        accuracy_cv = np.mean(scores)
        input_dim = X_train.shape[1]
        output_dim = len(np.unique(y_train))

        architecture = [input_dim] + list(hidden_layers) + [output_dim]
        n_params = 0

        for i in range(len(architecture) - 1):
            n_in = architecture[i]
            n_out = architecture[i + 1]
            n_params += (n_in + 1) * n_out

        compactness = 1 - (n_params / max_params)
        features_economy = 0 if self.n_features == 0 else (1 - selected_features.count("1") / self.n_features)

        fit = self.alpha * accuracy_cv + self.beta * compactness + self.gamma * features_economy

        return fit

    def _tournament(self, k=3):
        candidates = random.sample(self.population, k)
        winner = max(candidates, key=lambda chromosome: chromosome.fitness)
        return winner

    def _ranking(self):
        pass

    def _unique_cross(self, parent_1, parent_2):
        p1 = parent_1.binary_representation
        p2 = parent_2.binary_representation
        nf = self.n_features

        if nf > 0:
            cut_f = random.randint(0, nf)
            feat1 = p1[:cut_f] + p2[cut_f:nf]
            feat2 = p2[:cut_f] + p1[cut_f:nf]
        else:
            feat1 = feat2 = ""

        arch1_p1, arch1_p2 = p1[nf:nf+7], p2[nf:nf+7]
        child1_layer1 = arch1_p1[:3] + arch1_p2[3:]
        child2_layer1 = arch1_p2[:3] + arch1_p1[3:]

        a2_child1, a2_child2 = p1[nf+7], p2[nf+7]

        arch2_p1, arch2_p2 = p1[nf+8:nf+15], p2[nf+8:nf+15]
        child1_layer2 = arch2_p1[:3] + arch2_p2[3:]
        child2_layer2 = arch2_p2[:3] + arch2_p1[3:]

        a3_child1, a3_child2 = p1[nf+15], p2[nf+15]

        arch3_p1, arch3_p2 = p1[nf+16:nf+23], p2[nf+16:nf+23]
        child1_layer3 = arch3_p1[:3] + arch3_p2[3:]
        child2_layer3 = arch3_p2[:3] + arch3_p1[3:]

        child1_bits = feat1 + child1_layer1 + a2_child1 + child1_layer2 + a3_child1 + child1_layer3
        child2_bits = feat2 + child2_layer1 + a2_child2 + child2_layer2 + a3_child2 + child2_layer3

        child1 = MLPChromosome_genotype(binary_representation=child1_bits, n_features=nf)
        child2 = MLPChromosome_genotype(binary_representation=child2_bits, n_features=nf)
        return child1, child2

    def _random_init(self, n_init):
        self.population = []
        for _ in range(n_init):
            h1 = random.randint(1, 128)
            h2 = random.randint(1, 128)
            h3 = random.randint(1, 128)

            a2 = "1" if np.random.random() >= 0.5 else "0"
            a3 = "1" if np.random.random() >= 0.5 else "0"

            feature_mask = None
            if self.n_features > 0:
                feature_mask = [random.randint(0, 1) for _ in range(self.n_features)]
                if sum(feature_mask) == 0:
                    feature_mask[random.randint(0, self.n_features - 1)] = 1

            chromosome = MLPChromosome_genotype(
                hidden_layer_sizes=(h1, h2, h3),
                layers_switch=[a2, a3],
                feature_mask=feature_mask,
                n_features=self.n_features
            )
            self.population.append(chromosome)
        return self.population
