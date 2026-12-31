# Rules for this repository

- Read `README.md` first. Plain HTML, CSS and JavaScript. No build step for the website. The owner is a student who is new to GitHub: explain steps in simple English (near ASD-STE100), without em dashes.
- Anatomy goes in `data/`, never in `src/` (only the lists of labels for each region are there).
- Never put a real name or an email address in the files or the commits.
- Never invent a source or a number. All notes stay marked as drafts until somebody checks them.
- Do not add the course atlas, textbook text, or the kidney and inner ear models of Z-Anatomy (their licences do not allow it). This repository is public.
- Labels: at most 24 characters. Nothing may overlap. Colour is never the only sign.
- Target devices: Samsung Galaxy A05 (slow phone, 360 px wide) and an HP EliteBook.
- If you add or remove a file that the website uses, change `index.html` and the list and number in `sw.js`.

After a change:

    node tools/6-names.js           # must say "No bad names."
    node tools/4-single-file.js     # makes dist/body-atlas.html again
    node tools/5-check.js 360 740   # needs Playwright. Must say "No problems." Also 768 1024, and 1440 900 dark
