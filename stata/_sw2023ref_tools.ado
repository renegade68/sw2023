*! _sw2023ref_tools 0.1.0 11oct2026 - load matching point and analysis cores
program define _sw2023ref_tools
    version 16.1
    foreach api in swrf swrt {
        local loaded ""
        capture quietly mata: st_local("loaded",`api'_api_version())
        local vrc=_rc
        if `vrc' {
            if "`api'"=="swrf" {
                capture quietly mata: swrf_base((0\1\2))
                if !_rc {
                    di as error "Unversioned reference core loaded. Restart Stata with matching files."
                    exit 499
                }
                quietly findfile sw2023ref.mata
            }
            else quietly findfile sw2023ref_tools.mata
            quietly do "`r(fn)'"
            capture quietly mata: st_local("loaded",`api'_api_version())
            local vrc=_rc
        }
        local expected 0.3.1
        if "`api'"=="swrt" local expected 0.1.0
        if `vrc' | "`loaded'"!="`expected'" {
            di as error "Incompatible `api' core: expected `expected', found `loaded'. Restart Stata with matching files."
            exit 499
        }
    }
end
