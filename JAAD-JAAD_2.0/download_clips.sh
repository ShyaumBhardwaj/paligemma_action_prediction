#!/bin/bash
# Downloads the 346 JAAD videos into JAAD_clips/. Run from JAAD-JAAD_2.0/.
set -e
wget http://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip
unzip JAAD_clips.zip
rm JAAD_clips.zip
