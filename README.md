# Atelier2_DeepLearning : Classificateurs CNN et Vision Transformers pour la Classification MNIST
## Objectif : 
Se familiariser avec la bibliothèque PyTorch pour construire des architectures neuronales (CNN, Faster R-CNN, VGG16, AlexNet, ViT) pour des tâches de vision par ordinateur sur le dataset MNIST.

- ### Dataset : MNIST (Classification de chiffres manuscrits).
- ### Outils : PyTorch, Google Colab/Kaggle, GitHub.
- ### Tâches Principales :
- #### Partie 1 : Construire et comparer des classificateurs basés sur CNN (CNN personnalisé, Faster R-CNN, VGG16/AlexNet affinés). 

    - #### Partie 2 : Implémenter un Vision Transformer (ViT) from scratch et comparer avec la Partie 1.

    - ### Métriques : Accuracy, F1-Score, Loss, Temps d'Entraînement, Nombre de Paramètres.

Tous les expériences ont été exécutées sur GPU (CUDA). Les résultats incluent des visualisations, matrices de confusion et une analyse comparative détaillée.

## 📖 Table des Matières

- Partie 1 : Classificateur CNN
    - Question 1 : Architecture CNN Personnalisée
    - Question 2 : Faster R-CNN
    - Question 3 : Comparaison des Modèles
    - Question 4 : Fine-Tuning VGG16 et AlexNet

- Partie 2 : Vision Transformer (ViT)
    - Question 1 : Architecture ViT from Scratch
    - Question 2 : Interprétation et Comparaison

- Analyse Comparative
- Conclusions

## Partie 1 : Classificateur CNN
### Question 1 : Architecture CNN Personnalisée pour MNIST
#### Étape 1.1 : Chargement et Préparation des Données

![alt text](image.png)

Sortie :

![alt text](image-1.png)

#### Étape 1.2 : Définition de l'Architecture CNN

![alt text](image-2.png)

#### Étape 1.3 : Configuration GPU et Hyperparamètres

![alt text](image-3.png)

#### Étapes 1.4-1.6 : Entraînement et Évaluation

![alt text](image-4.png)

- Sortie d'Entraînement (10 époques) :

![alt text](image-5.png)

- Résultats Finaux :

![alt text](image-6.png)

### Question 2 : Faster R-CNN pour MNIST

#### Adaptation et Entraînement

![alt text](image-7.png)

- Paramètres : 11 175 370

![alt text](image-8.png)

- Sortie d'Entraînement (10 époques) : Haute accuracy dès l'époque 1 (~99.97 %).

![alt text](image-9.png)

- Résultats Finaux :

![alt text](image-10.png)

### Question 3 : Comparaison des Modèles

![alt text](image-11.png)

![alt text](image-12.png)

![alt text](image-13.png)

### Question 4 : Fine-Tuning VGG16 et AlexNet

#### - VGG16 :

![alt text](image-14.png)

![alt text](image-15.png)

#### - AlexNet :

![alt text](image-16.png)

![alt text](image-17.png)

## Comparaison Finale

![alt text](image-18.png)

![alt text](image-19.png)

## CONCLUSIONS DE LA PARTIE 1
### Observations principales:

#### 1. CNN Custom:
   - Léger et rapide à entraîner
   - Bonnes performances pour MNIST (dataset simple)
   - Architecture optimisée pour la tâche

#### 2. Faster R-CNN (adapté):
   - Conçu pour la détection d'objets, pas la classification
   - Temps d'entraînement plus long
   - Peut être sur-complexe pour MNIST

#### 3. VGG16 (Fine-tuned):
   - Bénéficie du pré-entraînement sur ImageNet
   - Excellentes performances grâce au transfer learning
   - Temps d'entraînement modéré

#### 4. AlexNet (Fine-tuned):
   - Architecture plus ancienne mais efficace
   - Transfer learning améliore les résultats
   - Bon compromis temps/performance

#### Conclusion Partie 1 : Faster R-CNN atteint la meilleure accuracy mais est lent en raison de sa complexité. Le CNN personnalisé est efficace pour MNIST.
#### - Pour MNIST, un CNN custom ou VGG16 fine-tuné sont les meilleurs choix.
#### - Les modèles pré-entraînés excellent grâce au transfer learning


## Partie 2 : Vision Transformer (ViT)
### Question 1 : Architecture ViT from Scratch

![alt text](image-20.png)

![alt text](image-21.png)

![alt text](image-22.png)

![alt text](image-23.png)

- Création du Vision Transformer

![alt text](image-24.png)

- Hyperparamètres :
![alt text](image-26.png)

![alt text](image-25.png)

#### - Sortie d'Entraînement (15 époques) :

![alt text](image-27.png)

#### - Résultats Finaux :

![alt text](image-28.png)

### Question 2 : Interpréter et Comparer avec la Partie 1
#### 📊 Analyse Comparative

![alt text](image-29.png)

#### INTERPRÉTATION COMPARATIVE DÉTAILLÉE
1️⃣  PERFORMANCE BRUTE (ACCURACY & F1-SCORE)

Classement par Accuracy:
   1. Faster R-CNN:    99.64% ⭐ (Meilleur)
   2. AlexNet:         99.51%
   3. CNN Custom:      99.40%
   4. VGG16:           99.15%
   5. ViT:             98.85%

Observations sur le Vision Transformer:
   • Accuracy de 98.85% : Très respectable mais légèrement inférieure aux CNNs
   • Écart de 0.79% avec le meilleur modèle (Faster R-CNN)
   • Sur MNIST (dataset simple), les CNNs maintiennent un léger avantage
   
   ➡️ POURQUOI?
      - Les CNNs ont un "inductive bias" spatial fort
      - Translation equivariance naturelle dans les convolutions
      - Les ViTs nécessitent plus de données pour exceller
      - MNIST est trop simple pour voir le plein potentiel du ViT

2️⃣  EFFICACITÉ TEMPORELLE (TRAINING TIME)

Classement par Rapidité:
   1. CNN Custom:      161s    ⚡ (Le plus rapide)
   2. ViT:             192s    ⚡⚡
   3. AlexNet:         492s
   4. Faster R-CNN:    1907s
   5. VGG16:           6278s   🐌 (Le plus lent)

Observations sur le Vision Transformer:
   • Temps d'entraînement: 192s (seulement 19% plus lent que CNN Custom)
   • 2.5x plus rapide qu'AlexNet
   • 10x plus rapide que Faster R-CNN
   • 32x plus rapide que VGG16
   
   ➡️ POURQUOI LE ViT EST RAPIDE?
      - Architecture relativement légère (305K paramètres)
      - Pas de redimensionnement d'images (travaille directement sur 28x28)
      - Attention multi-têtes bien optimisée dans PyTorch
      - Parallélisation efficace sur GPU


3️⃣  COMPLEXITÉ ARCHITECTURALE (PARAMÈTRES)

Classement par Nombre de Paramètres:
   1. CNN Custom:      50K     🪶 (Le plus léger)
   2. ViT:             305K    🪶🪶
   3. AlexNet:         5.7M
   4. Faster R-CNN:    11.2M
   5. VGG16:           15M     🏋️ (Le plus lourd)

Observations sur le Vision Transformer:
   • 305,034 paramètres (0.305M)
   • 6x plus de paramètres que CNN Custom
   • Mais 18x moins que AlexNet
   • 37x moins que Faster R-CNN
   • 49x moins que VGG16
   
   ➡️ EFFICACITÉ PARAMÉTRIQUE:
      - ViT: 98.85% / 0.305M = 324 accuracy points par million de params ⭐
      - CNN: 99.40% / 0.050M = 1988 points (meilleur, mais très petit)
      - AlexNet: 99.51% / 5.7M = 17.5 points
      - Faster R-CNN: 99.64% / 11.2M = 8.9 points
      - VGG16: 99.15% / 15M = 6.6 points
   ### Le ViT offre un excellent compromis entre taille et performance!    
      

4️⃣  ANALYSE ARCHITECTURALE: CNNs vs VISION TRANSFORMER

APPROCHE CONVOLUTIONNELLE (CNNs):

   Principes:
   ✓ Inductive bias spatial (localité)
   ✓ Translation equivariance
   ✓ Hiérarchie de features (low → high level)
   ✓ Champ réceptif limité mais structuré
   
   Forces:
   ✓ Très efficace sur petits datasets
   ✓ Peu de paramètres nécessaires
   ✓ Bien adapté aux images
   ✓ Rapide à entraîner
   
   Faiblesses:
   ✗ Difficulté à capturer les relations à longue distance
   ✗ Champ réceptif limité
   ✗ Architecture rigide

APPROCHE TRANSFORMER (ViT):

   Principes:
   ✓ Attention globale sur tous les patches
   ✓ Pas d'inductive bias (apprentissage de tout)
   ✓ Capture des dépendances à longue distance
   ✓ Architecture flexible
   
   Forces:
   ✓ Relations globales entre patches
   ✓ Scalable et flexible
   ✓ État de l'art sur gros datasets
   ✓ Bon compromis taille/performance
   
   Faiblesses:
   ✗ Nécessite plus de données
   ✗ Moins d'inductive bias
   ✗ Peut être over-engineered pour tâches simples

5️⃣  ANALYSE SPÉCIFIQUE À MNIST

Caractéristiques de MNIST:
   • Images 28x28 en niveaux de gris
   • 10 classes (chiffres 0-9)
   • Dataset simple et bien séparé
   • 60,000 images d'entraînement
   
Pourquoi les CNNs excellent sur MNIST:
   ✓ Dataset simple → pas besoin de capacité complexe
   ✓ Localité des features importante (formes de chiffres)
   ✓ Translation equivariance utile
   ✓ Peu de données → inductive bias aide

Performance du ViT sur MNIST:
   • 98.85% est excellent en absolu
   • Légère sous-performance relative aux CNNs
   • Le ViT n'a pas assez de données pour montrer sa vraie force
   • Architecture probablement "too much" pour MNIST
   
   ➡️ Sur des datasets plus complexes (ImageNet, COCO):
      Les ViTs surpassent généralement les CNNs!

6️⃣  IMPACT DU TRANSFER LEARNING

Modèles Pré-entraînés (VGG16, AlexNet, Faster R-CNN):
   • Bénéficient de l'apprentissage sur ImageNet
   • Features bas-niveau déjà apprises
   • Fine-tuning rapide et efficace
   
   Mais:
   ✗ Très lourds (5M à 15M paramètres)
   ✗ Temps d'entraînement long (redimensionnement 28x28→224x224)
   ✗ Overkill pour MNIST

Modèles from Scratch (CNN Custom, ViT):
   • Apprennent tout depuis zéro
   • Architectures optimisées pour la tâche
   • Plus légers et rapides
   
   ✓ Mieux adaptés pour MNIST


7️⃣  COURBES D'APPRENTISSAGE

![alt text](image-30.png)

Vision Transformer:
   Époque 1:  79.11% → 94.73% (test)  [Montée rapide!]
   Époque 5:  96.72% → 97.90%
   Époque 10: 98.49% → 98.43%
   Époque 15: 99.06% → 98.85% (final)

Observations:
   ✓ Convergence rapide les 5 premières époques
   ✓ Stabilisation progressive
   ✓ Pas de surapprentissage notable
   ✓ Learning rate scheduler efficace (CosineAnnealing)
   ✓ Gradient clipping aide à la stabilité

Comparaison avec CNN Custom:
   • CNN: Convergence plus rapide initialement
   • ViT: Amélioration plus régulière
   • CNN: Atteint 99%+ plus rapidement
   • ViT: Progression plus lisse


8️⃣  ANALYSE DES ERREURS (MATRICE DE CONFUSION)

![alt text](image-13.png)

Confusions typiques observées (exemple de la visualisation):
   • 5 → 6: Formes similaires
   • 4 → 9: Orientation proche
   • 7 → 1: Traits similaires

   Le ViT fait des erreurs similaires aux CNNs!
   → Les deux architectures capturent bien les patterns visuels

9️⃣  RECOMMANDATIONS PAR CAS D'USAGE

DÉPLOIEMENT EMBARQUÉ / EDGE:
   → CNN Custom
   Raison: Ultra-léger (50K params), rapide, excellent résultat

RECHERCHE / EXPÉRIMENTATION:
   → Vision Transformer
   Raison: Architecture moderne, flexible, potentiel de scaling

MEILLEURE ACCURACY ABSOLUE:
   → Faster R-CNN ou AlexNet
   Raison: Transfer learning puissant, +99.5% accuracy

MEILLEUR COMPROMIS GLOBAL:
   → Vision Transformer
   Raison: 98.85% accuracy, 192s training, 305K params
            Performance proche des meilleurs avec efficacité supérieure

DATASET LIMITÉ:
   → VGG16 / AlexNet (Transfer Learning)
   Raison: Features pré-apprises très utiles

DATASET VOLUMINEUX ET COMPLEXE:
   → Vision Transformer
   Raison: Scalabilité, attention globale, SOTA sur ImageNet

## CONCLUSION GÉNÉRALE
✅ CE QUE NOUS AVONS APPRIS:

1. Sur MNIST (dataset simple):
   • Les CNNs restent légèrement supérieurs en accuracy brute
   • Le ViT offre le meilleur compromis performance/efficacité
   • Le transfer learning est puissant mais parfois overkill

2. Forces du Vision Transformer:
   ✓ Excellent compromis entre accuracy, vitesse et taille
   ✓ Architecture moderne et scalable
   ✓ Capture des relations globales
   ✓ Potentiel énorme sur datasets complexes

3. Limitations observées:
   ✗ Besoin de plus de données pour dominer
   ✗ Légère sous-performance sur tâches très simples
   ✗ Manque d'inductive bias spatial

4. Perspectives:
   Le ViT brillerait davantage sur:
      - ImageNet (1000 classes, millions d'images)
      - COCO (détection d'objets complexes)
      - Datasets médicaux complexes
      - Vision tasks nécessitant contexte global

📊 VERDICT FINAL:
   Pour MNIST: CNN Custom gagne (simplicité + performance)
   En général: ViT est l'avenir de la vision par ordinateur!
   
   Le Vision Transformer représente un paradigm shift:
   de l'inductive bias explicite → à l'apprentissage de tout
