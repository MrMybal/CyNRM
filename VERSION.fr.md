# CyNRM 0.1.0

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.fr.md) · [MIT](LICENSE)

Le [projet CMake](CMakeLists.txt) déclare la version **0.1.0**. Ces notes décrivent les sources actuelles.

## Évolutions depuis la première implémentation

- L’échantillonnage volumétrique couvre le rayon entier dans la limite de `maxSteps`. Le parcours franchit les cellules vides par sauts plus longs.
- L’éclairage dynamique peut exploiter la densité seule. Le parcours de surface vérifie chaque pas accéléré avant d’avancer.
- Une image peut contenir plusieurs rendus avec des paramètres distincts. Un changement de résolution efface l’historique temporel.
- Le lecteur rejette les paramètres de ressources invalides. Les sessions CPU utilisent le réseau fourni par l’appelant.

## Limites d’intégration

Les rendus d’une même `VkNrmSession` partagent les tampons de sortie et l’historique temporel. Utilisez ou copiez chaque résultat avant d’enregistrer le suivant. Appelez `resetTemporalHistory()` lors d’un changement de caméra. Les résultats d’entraînement GPU peuvent varier d’une exécution à l’autre.

Consultez les exemples de la [référence technique en anglais](docs/TechnicalReference.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNRM/issues) pour les signalements en cours.
