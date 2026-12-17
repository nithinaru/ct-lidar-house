# lidar-archaeology

I found an old house under a Connecticut forest using free laser scans, without leaving my desk.

![The cellar hole, zoomed](final/post_3_zoom.jpg)

See the black square? That's a cellar hole, the stone-lined pit that sat under a farmhouse. The thin lines around it are the stone walls of its fields. A map from 1892 has two houses drawn at that spot.

## Why I built it

People on X keep finding things with AI. Black holes in telescope data. Lost ships from World War I. Possible ruins in the desert.

I wanted to try it too. But most of those end at "here's a candidate". I wanted something I could actually back up from home, with old records, before saying anything.

My first thought was California. It felt picked over. So I talked it through with an AI and learnt that the hills of eastern Connecticut are full of farms that were abandoned in the 1800s and grew back into forest. That's how I ended up there.

[add or cut anything here]

## Why laser scans

A normal air photo of a forest shows you trees. That's it.

LiDAR is a laser scanner on a plane. Some of the light gets between the leaves and hits the ground, so you can delete the trees and see the bare ground underneath. Connecticut scanned the whole state in 2023, down to half a metre, and gives it away for free.

A stone wall is only knee high. A cellar hole is a few metres wide. You'd never see either from above. In the laser data they're obvious.

## Photo to house, in four steps

**Here's the spot today.** Trees.

![photo](final/post_1_photo.jpg)

**Now take the trees off.** Same spot, same size. Every thin line is a stone wall.

![lidar](final/post_2_lidar.jpg)

**Look closer.** A square pit, sitting right inside the walled fields.

![zoom](final/post_3_zoom.jpg)

**Then pull up the old map.** 1892. Two houses, right there.

![1892 map](final/post_4_map_1892.jpg)

## How I got there

It wasn't one clean search. It went in rounds.

**First I tried a small area.** Nine square km. It gave me a spot that looked right, and I thought, okay, that's a candidate. I kept it as a backup and kept going.

**Then I went wide.** Two state forests, about 100 square km. Under all of it, 149 km of stone walls. This is one square km:

![One square km of stone walls](final/opener_wall_grid.jpg)

**That gave me 61 spots.** The script only knows two shapes, straight walls and square pits. These were the top 20:

![Top 20 candidates](final/top20_candidates.jpg)

**Most of them were nothing.** Stream banks. Boulder fields. An old railbed. One was somebody's garden.

**The good ones went up against old records.** An 1892 map, a 1934 air photo, a 1953 map, and a second laser flight from 2016. If a pit only shows in one flight, it's noise.

![Plate I, three panels](final/plate_i_3panel.jpg)

**Last check: does anyone already know about it?** OpenStreetMap, the National Register lists, state trail maps, and a plain web search.

## The one that fooled me

This was my favourite. Two walled lanes cross, and the cellar sits right on the corner.

![Plate II](final/plate_ii_2panel.jpg)

Then I opened the state's own trail map. It's on there, with a sign next to it. People hike past it.

So that one's real, but it isn't mine. I left it in because it shows the method works.

## The one that's real

Same checks, different result.

- Two houses on the 1892 map. Gone by the 1953 map.
- The pit shows in both the 2023 and the 2016 laser flights.
- No road or trail within 400 m.
- Not on any trail map, register or write-up I could find.

So the pit is there, and a house stood there. That part I can back up.

What I can't tell you is what it looks like on the ground. I haven't been, and neither has anyone else for this project. And the 1892 map is rough, so its house marks sit 80 to 100 m off the pit.

## Where is it

I'm keeping that private. Old sites get dug up and picked over, and I don't want to be the reason this one does.

So there are no coordinates and no place names anywhere in this repo. The pictures are turned a quarter turn too. All I'll say is it's in a state forest in eastern Connecticut.

If you work in archaeology or for the state and want to know, message me.

[one line from you: whether you've told the state archaeology office]

## Run it yourself

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv pip install --no-deps rvt-py
cp config.local.example.yaml config.local.yaml
```

Put the centre of your search area in `config.local.yaml`. It has to be in Connecticut. Then:

```bash
.venv/bin/python 05_scan.py scan        # scan the area, about 15 minutes
.venv/bin/python 05_scan.py rank        # ranked list and a contact sheet
.venv/bin/python 04_verify.py m3 1 2 3  # old-map boards for hits 1, 2 and 3
```

All the data is free and needs no account. I haven't tested this on a fresh machine yet.

| File | What it does |
|---|---|
| `sources.py` | downloads height maps, air photos, old maps, roads |
| `detect.py` | finds walls and pits |
| `05_scan.py` | scans and ranks |
| `04_verify.py` | builds the old-map boards |
| `06_known.py` | checks if a site is already known |
| `07_plates.py`, `08_opener.py`, `09_cards.py` | make the pictures |
| `00_`, `01_`, `03_` | the smaller test runs I did first |

## Data

- LiDAR and air photos: [CT ECO](https://cteco.uconn.edu/), UConn and CT DEEP
- Old maps: USGS Historical Topographic Map Collection
- Roads and known sites: OpenStreetMap, US Census TIGER
- Shading: [rvt-py](https://github.com/EarthObservation/RVT_py)
