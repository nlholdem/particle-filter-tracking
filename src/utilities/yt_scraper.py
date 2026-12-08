
"""yt_tag_finder.py - find YouTube videos that match a defined set of tags.

How it works
  1. Searches YouTube (Data API v3) using your tags as the query.
  2. Fetches the full details for every result, including the uploader's tags.
  3. Scores each video by how many of YOUR tags appear in ITS tags
     (and, optionally, its title/description), then filters and ranks them.

Setup
  - Get a free API key: https://console.cloud.google.com/ -> enable
    "YouTube Data API v3" -> Credentials -> Create API key.
  - export YOUTUBE_API_KEY="your-key"   (or pass --api-key)

Examples
  python yt_tag_finder.py --tags python "machine learning" tutorial
  python yt_tag_finder.py --tags python tutorial --mode all --pages 3
  python yt_tag_finder.py --tags-file tags.txt --in-text --min-match 2 --json

Quota note: each search page costs 100 units (default daily quota: 10,000);
fetching video details costs 1 unit per 50 videos.

No third-party packages needed - standard library only.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://www.googleapis.com/youtube/v3"


# --------------------------------------------------------------------- API ---
def api_get(endpoint, key, **params):
    params["key"] = key
    url = f"{API}/{endpoint}?{urllib.parse.urlencode(params)}"
    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")
        try:
            msg = json.loads(msg)["error"]["message"]
        except Exception:
            pass
        sys.exit(f"YouTube API error ({e.code}): {msg}")
    except urllib.error.URLError as e:
        sys.exit(f"Network error: {e.reason}")


def search_video_ids(key, query, pages, order, region, published_after):
    ids, token = [], None
    for _ in range(pages):
        params = dict(part="id", q=query, type="video", maxResults=50, order=order)
        if region:
            params["regionCode"] = region
        if published_after:
            params["publishedAfter"] = published_after
        if token:
            params["pageToken"] = token
        data = api_get("search", key, **params)
        ids += [it["id"]["videoId"] for it in data.get("items", [])]
        token = data.get("nextPageToken")
        if not token:
            break
    return list(dict.fromkeys(ids))  # de-duplicate, keep order


def fetch_details(key, ids):
    videos = []
    for i in range(0, len(ids), 50):
        data = api_get("videos", key, part="snippet,statistics",
                       id=",".join(ids[i:i + 50]))
        videos += data.get("items", [])
    return videos


# ---------------------------------------------------------------- matching ---
def norm(s):
    """Lower-case, drop '#', collapse whitespace: '#Machine  Learning' -> 'machine learning'."""
    return " ".join(s.lower().replace("#", " ").split())


def build_query(tags, mode):
    quoted = [f'"{t}"' if " " in t else t for t in tags]
    return " ".join(quoted) if mode == "all" else "|".join(quoted)  # '|' = OR in YouTube search


def matched_tags(video, tags, in_text):
    sn = video["snippet"]
    video_tags = {norm(t) for t in sn.get("tags", [])}
    text = f" {norm(sn.get('title', '') + ' ' + sn.get('description', ''))} " if in_text else ""
    return [t for t in tags if t in video_tags or (in_text and f" {t} " in text)]


# -------------------------------------------------------------------- main ---
def load_tags(args):
    tags = list(args.tags or [])
    if args.tags_file:
        with open(args.tags_file, encoding="utf-8") as f:
            tags += [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    tags = list(dict.fromkeys(norm(t) for t in tags if norm(t)))
    if not tags:
        sys.exit("No tags given. Use --tags and/or --tags-file.")
    return tags


def main():
    p = argparse.ArgumentParser(description="Find YouTube videos matching a set of tags.")
    p.add_argument("--tags", nargs="+", metavar="TAG", help='tags (quote multi-word ones: "deep learning")')
    p.add_argument("--tags-file", help="text file with one tag per line")
    p.add_argument("--mode", choices=["any", "all"], default="any",
                   help="any: at least --min-match tags; all: every tag (default: any)")
    p.add_argument("--min-match", type=int, default=1, help="minimum matched tags in 'any' mode (default 1)")
    p.add_argument("--in-text", action="store_true", help="also count tags found in title/description")
    p.add_argument("--pages", type=int, default=1, help="search pages of 50 results (default 1)")
    p.add_argument("--order", default="relevance",
                   choices=["relevance", "date", "viewCount", "rating"], help="search order")
    p.add_argument("--region", help="2-letter region code, e.g. GB")
    p.add_argument("--after", help="only videos published after this RFC3339 time, e.g. 2026-01-01T00:00:00Z")
    p.add_argument("--limit", type=int, default=25, help="max results to show (default 25)")
    p.add_argument("--json", action="store_true", help="output JSON instead of a table")
    p.add_argument("--api-key", default=os.getenv("YOUTUBE_API_KEY"), help="defaults to $YOUTUBE_API_KEY")
    args = p.parse_args()

    if not args.api_key:
        sys.exit("No API key. Set YOUTUBE_API_KEY or pass --api-key.")

    tags = load_tags(args)
    needed = len(tags) if args.mode == "all" else max(1, args.min_match)

    ids = search_video_ids(args.api_key, build_query(tags, args.mode),
                           args.pages, args.order, args.region, args.after)
    videos = fetch_details(args.api_key, ids)

    results = []
    for v in videos:
        m = matched_tags(v, tags, args.in_text)
        if len(m) >= needed:
            sn, st = v["snippet"], v.get("statistics", {})
            results.append({
                "title": sn["title"],
                "channel": sn["channelTitle"],
                "published": sn["publishedAt"][:10],
                "views": int(st.get("viewCount", 0)),
                "matched": m,
                "score": round(len(m) / len(tags), 2),
                "url": f"https://www.youtube.com/watch?v={v['id']}",
            })

    results.sort(key=lambda r: (len(r["matched"]), r["views"]), reverse=True)
    results = results[:args.limit]

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
        return

    print(f"Tags: {', '.join(tags)}  |  mode={args.mode}  |  "
          f"checked {len(videos)} videos, {len(results)} matched\n")
    for i, r in enumerate(results, 1):
        print(f"{i:>2}. {r['title']}")
        print(f"    {r['channel']} · {r['published']} · {r['views']:,} views")
        print(f"    matched {len(r['matched'])}/{len(tags)}: {', '.join(r['matched'])}")
        print(f"    {r['url']}\n")
    if not results:
        print("No matches. Try --mode any, a lower --min-match, --in-text, or more --pages.")


if __name__ == "__main__":
    main()