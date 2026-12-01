from .yame import crawl_yame
from .bitis import crawl_bitis
from .juno import crawl_juno
from .ivymoda import crawl_ivymoda
from .coolmate import crawl_coolmate
from .mia import crawl_mia
from .shopify_haravan import make_shopify_haravan_scraper

SCRAPERS = {
    "yame": crawl_yame,
    "bitis": crawl_bitis,
    "juno": crawl_juno,
    "ivymoda": crawl_ivymoda,
    "coolmate": crawl_coolmate,
    "watchstore": make_shopify_haravan_scraper("watchstore"),
    "leonardo": make_shopify_haravan_scraper("leonardo"),
    "aristino": make_shopify_haravan_scraper("aristino"),
    "rabity": make_shopify_haravan_scraper("rabity"),
    "matkinhshady": make_shopify_haravan_scraper("matkinhshady"),
    "mia": crawl_mia,
}
