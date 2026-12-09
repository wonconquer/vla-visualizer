"""Verify the learner route in a fresh real browser; optionally execute real jobs."""

import argparse
import asyncio
import json
from pathlib import Path
import re


async def verify(args):
    from playwright.async_api import async_playwright

    result = {
        "screenshots": [],
        "console_errors": [],
        "page_errors": [],
        "live_execution_requested": args.execute,
        "simulation_status": "NOT_REQUESTED",
        "viewport": {"width": 1440, "height": 1000},
    }

    def jobs():
        return len(list(args.artifact_root.glob("*/status.json"))) if args.artifact_root else None

    async with async_playwright() as runtime:
        browser = await runtime.chromium.launch(headless=True)
        context = await browser.new_context(
            viewport=result["viewport"],
            record_video_dir=str(args.output / "recordings"),
            record_video_size=result["viewport"],
        )
        page = await context.new_page()
        page.on("pageerror", lambda e: result["page_errors"].append(str(e)))
        page.on(
            "console",
            lambda m: result["console_errors"].append(m.text) if m.type == "error" else None,
        )
        await page.goto(args.url)

        async def screenshot(name):
            p = args.output / (name + ".png")
            await page.screenshot(path=str(p), full_page=True)
            result["screenshots"].append(str(p))

        async def navigate(name):
            await page.get_by_role("radio", name=name, exact=True).check()

        async def select(label, value):
            await page.get_by_role("combobox", name=label, exact=True).click()
            await page.get_by_role("option", name=value, exact=True).click()

        async def completed(prefix):
            await page.get_by_text(
                re.compile("^" + re.escape(prefix) + r" · (?:Run )?[0-9a-f]+ · completed")
            ).first.wait_for(timeout=240000)

        await page.get_by_role(
            "heading", name="Learn how a robot turns observations into actions"
        ).wait_for()
        await screenshot("01_start_here")
        await navigate("Beginner")
        await page.get_by_text(
            "Beginner lesson · observations, instructions, and actions", exact=True
        ).click()
        await page.get_by_role("radio", name="Instruction", exact=True).check()
        await page.get_by_role(
            "radio", name="Simulator step record and updated scene", exact=True
        ).check()
        await page.get_by_role("button", name="Check understanding", exact=True).click()
        await page.get_by_text("Correct. Language specifies the goal.", exact=False).wait_for()
        await screenshot("02_beginner")
        await navigate("Intermediate")
        await page.get_by_role(
            "button", name="Open verified recorded comparison", exact=True
        ).click()
        await page.get_by_text(
            "Matched observation, checkpoint, processors, seed and measured initial noise.",
            exact=True,
        ).first.wait_for()
        await screenshot("03_guided_recording")
        if args.execute:
            await page.get_by_role("button", name="Run guided comparison", exact=True).click()
            await completed("Matched experiment")
            await screenshot("04_guided_live_result")
        await navigate("Advanced")
        await page.get_by_role("textbox", name="Your hypothesis", exact=True).fill(
            "The authored wording may change language tokens and predicted targets."
        )
        await page.get_by_role(
            "textbox", name="Author a pick-and-place instruction variation", exact=True
        ).fill("Lift the cube carefully and place it inside the box.")
        if args.execute:
            await page.get_by_role("button", name="Run authored experiment", exact=True).click()
            await completed("Matched experiment")
            await page.get_by_text("Record your conclusion", exact=True).click()
            await page.get_by_role("textbox", name="Your claim", exact=True).fill(
                "This claim concerns only measured prediction differences."
            )
            await page.get_by_role(
                "textbox", name="Evidence from tokens and action differences", exact=True
            ).fill("Compare the recorded tokens and dimension-specific curves.")
            await page.get_by_role(
                "textbox", name="A limitation of your conclusion", exact=True
            ).fill("No environment task success was measured.")
            async with page.expect_download() as download_info:
                await page.get_by_role(
                    "button", name="Download experiment notebook", exact=True
                ).click()
            download = await download_info.value
            await download.save_as(str(args.output / "authored_notebook.json"))
        await screenshot("05_advanced")
        await navigate("Beginner")
        before = jobs()
        await page.get_by_role("button", name="Open recorded 10-iteration loop", exact=True).click()
        frame = page.frame_locator('iframe[title*="smolvla_pipeline"]')
        glyph = frame.locator('.glyph[data-key="vision_top"]').first
        preview = frame.locator("#hover-preview")
        await glyph.hover()
        await preview.wait_for(state="visible")
        await screenshot("06_hover")
        await glyph.click()
        await frame.locator("#inspector").wait_for(state="visible")
        await screenshot("07_pinned")
        await page.keyboard.press("Escape")
        await navigate("Overview")
        await navigate("Beginner")
        await glyph.scroll_into_view_if_needed()
        await glyph.focus()
        await preview.wait_for(state="visible")
        box = await preview.bounding_box()
        assert (
            box
            and box["x"] >= 0
            and box["y"] >= 0
            and box["x"] + box["width"] <= 1441
            and box["y"] + box["height"] <= 1001
        )
        await glyph.press("Enter")
        await frame.locator("#inspector").wait_for(state="visible")
        await page.keyboard.press("Escape")
        await select("Current exploration stage", "Current action sample xₜ")
        await page.get_by_role("button", name="Play", exact=True).click()
        await page.wait_for_timeout(10000)
        assert await page.get_by_role("button", name="Play", exact=True).is_disabled()
        await page.get_by_role("button", name="Pause", exact=True).click()
        assert jobs() == before, "Visualization-only interaction submitted a job"
        await page.set_viewport_size({"width": 1024, "height": 900})
        await screenshot("08_narrow_pipeline")
        await page.set_viewport_size(result["viewport"])
        await navigate("Developer View")
        await screenshot("09_developer")
        assert not re.search(
            r"/(?:data|home)/[A-Za-z0-9_]", await page.locator("body").inner_text()
        )
        if args.execute:
            await navigate("Advanced")
            await page.get_by_role("radio", name="Training and checkpoints", exact=True).check()
            await page.get_by_role("button", name="Start tiny training", exact=True).click()
            await completed("Real training")
            await page.get_by_role(
                "button", name="Run inference with saved checkpoint", exact=True
            ).click()
            await completed("Trained-checkpoint inference")
            await screenshot("10_saved_checkpoint_inference")
        await navigate("Simulation")
        await page.get_by_role("button", name="Recheck", exact=True).click()
        start = page.get_by_role("button", name="Run simulation", exact=True)
        if await start.is_disabled():
            result["simulation_status"] = "BLOCKED_PREREQUISITES"
        elif args.execute:
            await start.click()
            await completed("Simulation")
            replay = page.get_by_text(re.compile(r"Saved replay · Original run [0-9a-f]+"))
            await replay.wait_for(timeout=240000)
            result["simulation_replay"] = await replay.inner_text()
            video = page.locator("video")
            await video.wait_for(timeout=30000)
            await video.evaluate("(player) => player.play()")
            await page.wait_for_function("document.querySelector('video').currentTime > 0")
            result["simulation_status"] = "COMPLETED_VIDEO_PLAYED"
        await screenshot("11_simulation")
        await context.close()
        await browser.close()
    result["status"] = "PASS_BROWSER_ROUTE" if not result["page_errors"] else "FAIL_BROWSER_ERRORS"
    result["scope"] = (
        "Inspect screenshots for readability and clipping. Simulation and task success require their own real record."
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7860")
    parser.add_argument("--output", type=Path, default=Path("outputs/final_browser"))
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Explicitly run guided/authored experiments, two-step training and checkpoint inference",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        help="Optional matching server artifact root for zero-new-job assertions",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        result = asyncio.run(verify(args))
    except Exception as exc:
        result = {
            "status": "BLOCKED_OR_FAILED",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "screenshots": [str(p) for p in sorted(args.output.glob("*.png"))],
            "browser_verified": False,
        }
    (args.output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "PASS_BROWSER_ROUTE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
