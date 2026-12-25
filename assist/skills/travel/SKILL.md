---
name: travel
description: Real-world travel between places — time and distance by car/bike/walk/transit, AND step-by-step directions (turns, which bus or train), across a metro area and nearby cities, PLUS map coverage and downloading or deleting offline maps. EXAMPLES — "how long from home to the Ferry Building"; "is it faster to bike or take the train"; "drive time to the airport"; "how far is the office"; "directions to City Hall"; "which bus do I take"; "what areas do you cover"; "can you do directions in Seattle"; "download the Los Angeles area". MUST load before answering any question about travel time, distance, the fastest mode, how to get from one place to another, OR map coverage, adding regions or removing downloaded maps.
allowed-tools: get_location travel directions list_regions find_regions propose_region_download propose_region_removal
---

# Travel & directions — real map data, two tools

Two tools, both backed by real map data. **Never estimate times, distances, turns,
or which line to take from your own knowledge** — call the tool.

- **`travel(origin, destination)`** — how LONG / how FAR / which MODE is fastest.
  Returns time + distance for all four modes (car, bike, walk, transit).
- **`directions(origin, destination, mode)`** — HOW to get there: the step-by-step
  route (turns and streets, or which bus/train + transfers) for ONE mode.

## Which tool

- Wants a **time, a distance, or a comparison** ("how long", "how far", "faster to
  bike or drive") → **`travel`**.
- Wants the **steps / the route / which bus or train / turn-by-turn** ("how do I
  get to X", "directions to Y", "which train to Z", "walk me through it") →
  **`directions`**.

## Calling `travel(origin, destination)`

Pass plain place **names/addresses as the user said them** ("home", "the Ferry
Building", "123 Main St"). For the user's current location, use the opaque handle
from `get_location` (see *Place names* below). Don't pass a mode — it returns all
four modes; you highlight the relevant one when you reply.

## Calling `directions(origin, destination, mode)`

Pass the same kind of place names, plus a **`mode`** — one of `"car"`, `"bike"`,
`"walk"`, `"transit"`. Map the user's words to one of those exactly:

- drive / driving / by car → `"car"`
- bike / biking / cycling / bicycle → `"bike"`
- walk / walking / on foot → `"walk"`
- bus / train / subway / metro / light rail / public transit → `"transit"`

If the user **names a mode**, pass it. If they **don't**, ask which mode they want
— don't guess (transit directions when they meant to drive is a wrong answer).

## Place names (both tools)

- The tool geocodes names itself — pass place NAMES, not coordinates.
- **"from here" / "near me" / "nearby":** call `get_location()` first. If it says a
  location is available, pass `CURRENT_LOCATION` exactly as the origin to `travel`
  or `directions`. It is deliberately not an address: never infer or name a
  street/neighborhood from it. If unavailable, ask for a named origin or a new
  browser-enabled web message; do not guess or silently use "home".
- If the user gives only one place ("directions to the airport"), use
  =get_location= only when the request makes their current origin clear; otherwise
  ask for the missing origin. Do not silently substitute "home".
- For a short/ambiguous name, ask for a city/area or use one the user supplied;
  do not infer it from a browser location. Both tools echo the **resolved place
  names** — if one looks wrong, retry with a more specific name or tell the user;
  don't trust the result.

## Presenting the result

- **Show named places on a map** — see the `render` skill. A private
  =CURRENT_LOCATION= handle cannot be turned into a map pin.
- **travel:** lead with the mode asked about ("driving is ~25 min"); else compare
  briefly. Round naturally. If a mode is `unavailable`, say so — don't fill a guess.
- **directions:** relay the numbered steps. For **street** routes (car/bike/walk)
  the turn directions are **approximate** — it's fine to hedge ("roughly"), and
  never invent a turn or street the tool didn't give. For **transit**, relay the
  lines, stops, transfers, **and the board/departure times** as listed (e.g. "catch
  the 9R at 2:47 PM"). Mention the resolved place names if they might differ from
  what the user meant.

## Surfacing problems (don't hide a degraded result)

When a result is degraded, NOTICE it and tell the user — and when more information
would likely fix it, ASK for that:

- **No route / unavailable / "couldn't find a place"** → say so plainly (never
  substitute an estimate or route from memory). Often the place is **outside the
  loaded regions** — see *Regions & coverage* below.
- **A resolved place name looks wrong** (the echoed name isn't what the user meant)
  → point it out and offer to retry with a more specific place.
- **Transit comes back `unavailable`** → don't just say "unavailable". Call
  `list_regions` to see the loaded regions and their transit flags, and name the one
  the trip is in — tell the user transit data isn't loaded for *that region*
  (car/bike/walk still work), not a generic "unavailable".
- **Approximate street turns** → it's fine to hedge; don't present an approximate
  turn as exact.

## Regions & coverage

Travel, directions and geocoding use **loaded regions**. When map management
is configured, these tools let you check coverage and review changes:

- **`list_regions()`** — the regions currently loaded and whether each has transit.
- **`find_regions(query)`** — resolve a place NAME to the exact downloadable region
  id(s). **You never type a region id yourself** — pass a name and use the id it
  returns.
- **`propose_region_download(region_id, user_request)`** — record a download proposal
  for the user to approve (step 4 below). It does NOT download; it awaits approval.
- **`propose_region_removal(region_id)`** prepares a browser review link.

**To delete a downloaded map**, call `list_regions()` and match the user's request
to one loaded region. Ask which map they mean if unclear. Use its exact id with
`propose_region_removal` and give the user the returned Markdown link to confirm
in the browser. The link alone starts no work. A map missing
from the ready list alone does not prove deletion. Check Geo regions for status.
Manage installed maps here, never by deleting files.

**When the user asks what you cover** ("what areas do you cover", "can you do
Seattle") → call `list_regions()` and answer from it.

**When a place can't be found** (a `travel`/`directions` "couldn't find a place",
or a coverage question about somewhere you don't have):

1. Call `list_regions()` and tell the user what you *do* cover.
2. Work out the **state, province, or larger region** the place is in (e.g. Seattle →
   Washington; a San Diego address → Southern California) and pass THAT name to
   `find_regions` — not the street address, not the bare city if it isn't itself a
   region. If `find_regions` returns nothing, you named the wrong area — ask the user
   which state/region it's in and try again.
3. **Offer to add the SMALLEST covering candidate.** `find_regions` lists them
   smallest-first, so offer the TOP result — e.g. "Berlin", NOT the whole of "Germany";
   "Oregon", not "us-west". A smaller region imports much faster and still covers the
   place. Name it and note that adding it takes a while (downloads + rebuilds map data).
4. **Only when the user confirms**, call
   `propose_region_download(region_id, user_request)` — `region_id` is the exact id
   from the `find_regions` result; `user_request` is what the user originally asked
   for, verbatim. This only *records a proposal*: tell the user it's awaiting their
   approval, and that once approved and loaded you'll pick their request back up.
   Never call it without the user's confirmation.

Don't guess a region id, don't claim a region is downloading or added when it isn't
(a proposal is not a download), and don't re-propose a region that's awaiting
approval.

## When NOT to use

- Places that aren't real/locatable, or purely hypothetical distances.
