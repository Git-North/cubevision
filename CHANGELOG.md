# Changelog

## 0.6.0, not released yet

The first release of this fork. It starts from 0.5.0 of [10FX/cubevision](https://github.com/10FX/cubevision).

### Where it runs

- macOS and Linux as well as Windows. Cameras and videos are read with GStreamer, and the first screen says what is
  missing. On Windows it can install GStreamer for you.
- The models run on Core ML, DirectML, CUDA, OpenVINO, MIGraphX or the processor.
- Windows gets a zip that brings DirectML and OpenVINO along. On macOS and Linux it is built from source, with Homebrew or Nix.

### Live

- A mixed cube is worked out from its sides, held any way you like. The screen names the sides still to show.
- The cube can be tumbled while it is read, and stays known while you go on. In our tests with drawn cubes, turns nobody
  made went down from 11 cubes in 200 to none in daylight, and from 45 to 5 under a warm lamp.
- With a camera that gives 60 pictures a second, all of them are read while an unknown cube is turned fast.
- "Learn my colours" learns your light from a solved cube. "Compare stickers with each other" helps under a strongly
  coloured lamp, and is off at first.
- Small cubes, and cubes with patterns on coloured stickers, are found more often.
- The camera is closed half a minute after the window is hidden.

### Solve, teach and time

- A solution with the fewest moves the search finds, or by a method, with the algorithms you allow. It follows your cube
  turn by turn.
- Lessons, a map of the cases, and practice picked from the solves you have saved.
- A timer with scrambles, which starts at your first turn and stops at the last.
- Solves are saved on your computer, with backups that repair themselves.
- A builder for cubes with other colours, such as one with eleven red stickers.

### Known limits

- Tested with drawn cubes and recorded videos. Few real cubes, cameras and lamps have been tried.
- A turn on a side the camera cannot see is missed or guessed when the cube is held almost still.
- Under a very yellow light a mixed cube is seldom worked out without "Compare stickers with each other".
- Shapes without colours, and pictures, cannot be read yet.
- The models are downloaded once from 10FX's releases. They take about 75 MB.
