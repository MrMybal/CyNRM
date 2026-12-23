<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="docs/TechnicalReference.md">Référence technique (EN)</a><br>
      <a href="https://github.com/MrMybal/CyNRM">Dépôt GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Cy Neural Raymarching</strong><br>
      <sub>C++20 · CPU · Vulkan 1.3 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>À compiler</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNRM</h1>

**CyNRM** transforme un volume ou un champ de distance signée en un modèle compact que le moteur de rendu échantillonne le long d’un rayon. Utilisez-le pour afficher des nuages, de la fumée, du feu ou des surfaces implicites dans un moteur C++.

> **0.1.0** · La version CPU permet de préparer et de rendre les deux types de ressources. Consultez les [notes de version et limites](VERSION.fr.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNRM/issues).

| Nuage à pleine résolution | Normales d’une arche implicite |
|:---:|:---:|
| [![Nuage à pleine résolution](assets/screenshots/cynrm_cloud_full.png)](assets/screenshots/cynrm_cloud_full.png) | [![Normales d’une arche implicite](assets/screenshots/cynrm_surface_normals.png)](assets/screenshots/cynrm_surface_normals.png) |

## Choisir un mode de rendu

Commencez par `cynrm-bake`. L’outil lit une scène procédurale ou une grille brute `CYV3` et écrit un fichier `.cynrm`. Une grille d’occupation permet au moteur de sauter les régions vides avant d’évaluer le réseau.

- **Volumes.** Intégrez la densité et la couleur le long du rayon. Utilisez l’éclairage précalculé pour une scène fixe ou modifiez `RaymarchSettings::dynamicLight` pour déplacer le soleil sans recalculer le modèle.
- **Surfaces.** Parcourez le champ de distance signée jusqu’à la première intersection. Le moteur récupère une profondeur, une normale dans le repère du monde et un masque d’intersection.
- **Résolution réduite.** Effectuez le rendu à la moitié ou au quart de la résolution, reprojetez l’historique puis reconstruisez l’image à partir de la profondeur. Réinitialisez l’historique après une coupure de caméra.

---

## Installation

Compilez les sources avec un compilateur C++20, CMake 3.23 ou plus récent et Ninja. Sous Windows, utilisez un terminal développeur Visual Studio x64. La version CPU fonctionne sans GPU, Vulkan ni Slang.

Placez [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) dans un dossier voisin. La version minimale acceptée est CyNNL 0.4.0.

## Sources, compilation et bibliothèques nécessaires

### Compiler et tester sur CPU

Partez d’un dossier vide. Si vous avez déjà CyNNL, ignorez la première commande et indiquez son dossier dans `CYNNL_DIR`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNRM.git
cd CyNRM
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNRM_ENABLE_VULKAN=OFF
cmake --build build/cpu
ctest --test-dir build/cpu --output-on-failure
```

### Préparer un petit nuage

```sh
./build/cpu/cynrm-bake --scene cloud --res 32 --backend cpu --preset tiny --steps 4 --batch 256 --output build/cpu/cloud.cynrm
```

Le fichier `build/cpu/cloud.cynrm` permet de vérifier toute la chaîne d’écriture en quatre étapes. Pour une surface, utilisez `--scene arch`. Augmentez le nombre d’itérations avant de juger la qualité visuelle.

### Intégrer la bibliothèque au moteur

Liez `cynrm::core` pour les fichiers et le rendu CPU, `cynrm::bake` pour l’entraînement et `cynrm::vk` pour Vulkan. Appelez `beginFrame(slot)` après la fin des travaux GPU qui utilisent cet emplacement.

<details>
<summary><strong>Compiler la version Vulkan facultative</strong></summary>

Utilisez un périphérique et un pilote Vulkan 1.3 ou ultérieur offrant les fonctions nécessaires au mode choisi. Ajoutez `slangc` au `PATH` ou indiquez son exécutable dans `CYNNL_SLANGC_PATH`. Les commandes ci-dessous désactivent le téléchargement automatique du compilateur.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNNL_DIR=../CyNNL -DCYNRM_ENABLE_VULKAN=ON -DCYNNL_FETCH_SLANG=OFF
cmake --build build/vk
ctest --test-dir build/vk --output-on-failure
```

La bibliothèque intègre le SPIR-V par défaut. Utilisez `-DCYNRM_EMBED_SPIRV=OFF` pour charger les fichiers de shaders à l’exécution.

</details>

---

## Licence

CyNRM est distribué sous [licence MIT](LICENSE). Conservez les mentions de copyright et d’autorisation lors de la redistribution du code.

### Bibliothèques et outils

| Composant · source | Licence · texte | Rôle et périmètre |
|---|---|---|
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Exécution des réseaux sur CPU et, en option, sur Vulkan. |
| [Vulkan-Headers 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/vulkan-headers) | [Apache-2.0 OU MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Déclarations Vulkan pour la compilation GPU. |
| [volk 1.4.350](https://github.com/MrMybal/CyNNL/tree/main/third_party/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Chargement des fonctions Vulkan pour le GPU. |
| [doctest 2.4.11](https://github.com/MrMybal/CyNNL/tree/main/third_party/doctest) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/doctest/LICENSE.txt) | Suites de tests uniquement. |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/tree/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compile les shaders GPU en SPIR-V pendant la construction. |

## Références et liens

- [Référence technique, exemples et mesures (EN)](docs/TechnicalReference.md)
- [Format des ressources et cycle d’une image (EN)](docs/ARCHITECTURE.md)
- [Parcours des rayons sur CPU](include/cynrm/core/raymarch_cpu.hpp)
- [Session Vulkan](include/cynrm/vk/session_vk.hpp)
- [Module Slang public](shaders/public/cynrm.slang)
- [Notices des dépendances de CyNNL](https://github.com/MrMybal/CyNNL/blob/main/third_party/README.md)
- [Notes de version](VERSION.fr.md)
- [Dépôt GitHub](https://github.com/MrMybal/CyNRM)
- [Issues](https://github.com/MrMybal/CyNRM/issues)
