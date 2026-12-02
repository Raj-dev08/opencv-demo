from playwright.sync_api import sync_playwright
import random, time, json, csv, re

PROFILE_DIR = "./li_profile"
KEYWORDS = "backend developer"
LOCATION = "India"
MAX_PAGES = 3  # ~25 jobs per page

def human_pause(a=1.5, b=3.5):
    time.sleep(random.uniform(a, b))

def build_url(start=0):
    kw = KEYWORDS.replace(" ", "%20")
    loc = LOCATION.replace(" ", "%20")
    return f"https://www.linkedin.com/jobs/search/?keywords={kw}&location={loc}&start={start}"

def extract_cards(page):
    """Pull job cards using the stable componentkey attribute + aria-labels
    instead of LinkedIn's auto-hashed CSS classes (which change per build)."""
    results = []
    cards = page.locator('div[role="button"][componentkey^="job-card-component-ref-"]')
    count = cards.count()

    for i in range(count):
        card = cards.nth(i)
        try:
            componentkey = card.get_attribute("componentkey")
            job_id = componentkey.split("-")[-1]
            job_link = f"https://www.linkedin.com/jobs/view/{job_id}/"

            # title comes from the dismiss button's aria-label: "Dismiss <title> job"
            title = None
            dismiss_btn = card.locator('button[aria-label^="Dismiss "]').first
            if dismiss_btn.count() > 0:
                label = dismiss_btn.get_attribute("aria-label") or ""
                title = re.sub(r"^Dismiss ", "", label)
                title = re.sub(r" job$", "", title)

            # company + location are the 2nd and 3rd <p> tags inside the card
            paragraphs = card.locator("p")
            p_count = paragraphs.count()
            company = paragraphs.nth(1).inner_text().strip() if p_count > 1 else None
            location = paragraphs.nth(2).inner_text().strip() if p_count > 2 else None

            results.append({
                "job_id": job_id,
                "title": title,
                "company": company,
                "location": location,
                "link": job_link,
            })
        except Exception as e:
            print(f"  skip card {i}: {e}")

    return results

def scrape_jobs(headless=False):
    all_results = []
    seen_ids = set()

    with sync_playwright() as p:
        context = p.chromium.launch_persistent_context(
            PROFILE_DIR,
            headless=headless,
            viewport={"width": 1280, "height": 900},
        )
        page = context.new_page()

        for page_num in range(MAX_PAGES):
            start = page_num * 25
            url = build_url(start)
            page.goto(url)
            human_pause(3, 5)  # the "AI-powered" search backend is slower than old search

            if "login" in page.url or "authwall" in page.url or "checkpoint" in page.url:
                print("Session expired or checkpoint hit — re-run login_once().")
                break

            # scroll to trigger lazy-loaded cards in the virtualized list
            for _ in range(5):
                page.mouse.wheel(0, 700)
                human_pause(0.8, 1.6)

            cards_data = extract_cards(page)
            if not cards_data:
                print(f"No cards found on page {page_num + 1} — stopping.")
                break

            new_on_page = 0
            for job in cards_data:
                if job["job_id"] in seen_ids:
                    continue
                seen_ids.add(job["job_id"])
                all_results.append(job)
                new_on_page += 1

            print(f"Page {page_num + 1}: {new_on_page} new jobs (total {len(all_results)})")

            if new_on_page == 0:
                break

            human_pause(2, 5)

        context.close()
    return all_results

def save(results):
    with open("jobs.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    with open("jobs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["job_id", "title", "company", "location", "link"])
        writer.writeheader()
        writer.writerows(results)

    print(f"Saved {len(results)} jobs to jobs.json and jobs.csv")

if __name__ == "__main__":
    jobs = scrape_jobs(headless=False)
    save(jobs)