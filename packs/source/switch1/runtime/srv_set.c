// "set": system settings a title may read. The console language is American English, the region
// the Americas; titles choose their own language from these through the application control data.
#include "horizon.h"

#include <string.h>

// The language codes in the system's order (Language enum): the code is the name's bytes as a u64.
static const char *const languages[] = {
    "ja", "en-US", "fr", "de", "it", "es", "zh-CN", "ko", "nl",
    "pt", "ru", "zh-TW", "en-GB", "fr-CA", "es-419", "zh-Hans", "zh-Hant", "pt-BR",
};
enum { NLANG = sizeof languages / sizeof languages[0], NLANG_V1 = 15, LANG_EN_US = 1, REGION_USA = 1 };

static uint64_t code(int i) {
    uint64_t c = 0;
    memcpy(&c, languages[i], strlen(languages[i]));
    return c;
}

static void list_codes(Req *r, Buf b, int max) {
    int n = 0;
    while (n < max && (uint64_t)(n + 1) * 8 <= b.size) {
        uint64_t c = code(n);
        memcpy((void *)(b.addr + (uint64_t)n * 8), &c, 8);
        n++;
    }
    out_u32(r, (uint32_t)n);
}

static void set_handle(SObj *self, Req *r) {
    switch (r->cmd) {
    case 0: // GetLanguageCode
        out_u64(r, code(LANG_EN_US));
        return;
    case 1: // GetAvailableLanguageCodes -> C buffer
        list_codes(r, r->c[0], NLANG_V1);
        return;
    case 2: { // MakeLanguageCode(language)
        uint32_t l = in_u32(r, 0);
        if (l >= NLANG) r->rc = 0x4e269; // settings (105): invalid language (625)
        else out_u64(r, code((int)l));
        return;
    }
    case 3: // GetAvailableLanguageCodeCount
        out_u32(r, NLANG_V1);
        return;
    case 4: // GetRegionCode
        out_u32(r, REGION_USA);
        return;
    case 5: // GetAvailableLanguageCodes2 -> B buffer
        list_codes(r, buf_out(r, 0), NLANG);
        return;
    case 6: // GetAvailableLanguageCodeCount2
        out_u32(r, NLANG);
        return;
    }
    unknown_cmd(self, r);
}

SObj *srv_set_open(void) { return sobj_new("set", set_handle, NULL); }
