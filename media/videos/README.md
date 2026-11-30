# Simulation Videos

Put **short simulation clips** here and link them from the main README (Section 4).

## Guidelines
- Format: `.mp4` (H.264) or `.gif`
- Size: **keep each file under 20 MB** (GitHub web upload limit is 25 MB; hard limit 100 MB)
- Name files descriptively: `week3_random_policy.mp4`, `final_trained_flat_terrain.mp4`

## Longer videos → YouTube
Upload long or high-resolution videos to your group's YouTube channel (unlisted is fine) and list them below and in the main README.

| Video | Link |
|---|---|
| <Full demo> | <https://youtube.com/...> |

## Tip: compress a video with ffmpeg
```bash
ffmpeg -i input.mp4 -vcodec libx264 -crf 28 -vf "scale=1280:-2" output.mp4
```
