# Body atlas

A 3D atlas of the whole body: vessels, nerves, lymph, muscles, bones, joints that move, organs, fascia, bursae, skin, cross-sections, spaces and groups. Plain HTML, CSS and JavaScript.

**Open it:** https://metabomap-lab.github.io/body-atlas/

On a phone, open the menu of the browser and select "Add to Home screen" or "Install app". After the first visit it also works without a connection. `dist/body-atlas.html` has everything in one file, so you can also send that file to a person.

- `data/regions/`: the notes of each region, and all the muscles. `data/organs.js`: the organs. `data/places.js`: the parts of the bones and organs. `data/spaces.js`: spaces, holes, pouches, plexuses and groups. `data/groups.js`: the muscle groups and compartments. `data/joints.js` and `data/moves.js`: the joints and their movements. `data/fascia.js`: fascia, bursae, tendon sheaths. `data/sections.js`: the cross-sections. `data/bones.js` and `data/small.js`: bones, small vessels, nerves and nodes. `data/looks.js`: colours. `index.html` names each file.
- `tools/drawn.py`: the parts that we draw ourselves. `tools/fascia.py`: the sheets of fascia that we draw. `tools/skin.npz`: the male and the female skin, already fitted to the skeleton.
- `data/parts.json`, `data/body.bin.gz`, `data/near.json`: the 3D shapes. The tools make them.
- `src/body.js`: drawing and camera. `src/ui.js`: screens. No anatomy facts go in `src/`, except the lists of labels for each region.
- `dist/body-atlas.html`: everything in one file.

To make the 3D shapes again, clone https://github.com/LluisV/Z-Anatomy (branch PC-Version) and use Python with `bpy`, `numpy`, `scipy`, `scikit-image` and `trimesh`, and Node with `meshoptimizer`:

    python tools/0-read-models.py <file.fbx> <folder>/<name>     # for each of: CardioVascular41, LymphoidOrgans100, MuscularSystem100, NervousSystem100, SkeletalSystem100, VisceralSystem100, Joints100, Regions
    python tools/1-prepare.py <folder> <work> tools/muscles.json
    node tools/2-pack.mjs <work> <folder with node_modules>
    python tools/3-neighbours.py <work>
    node tools/6-names.js           # must say "No bad names."
    node tools/4-single-file.js     # after each change
    node tools/5-check.js 360 760   # must say "No problems." Also use 768 1024, and 1440 900 dark

## Sources and licences
- 3D shapes: Z-Anatomy, CC BY-SA 4.0, made from BodyParts3D, (c) The Database Center for Life Science, CC BY-SA 2.1 Japan. Our changed shapes keep CC BY-SA 4.0.
- Our own drawing, from the usual position: the parts in `tools/drawn.py` (female organs, inner ear, perineal muscles, some nerves and vessels), and many sheets of fascia in `tools/fascia.py`.
- Skin, male and female: the base model of MakeHuman (https://github.com/makehumancommunity/makehuman), CC0 1.0. We closed the eyes, took the hair away and fitted it to this skeleton. The female skin is also on the male skeleton.
- Not used, because their licences do not allow commercial use: the kidney and inner ear models in Z-Anatomy. The kidneys here are our own shape.
- The lymph vessels, the lymph trunks and the thoracic duct are our own drawing.
- three.js: MIT. Atkinson Hyperlegible: SIL Open Font License.
- The course atlas is not here. Do not add it.
- All notes are drafts. Nobody has checked them against a textbook.
