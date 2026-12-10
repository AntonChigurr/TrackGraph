set(hits "cli-hits.csv")
set(geometry "cli-geometry.csv")
set(hit_header "hit_id,x,y,z,volume_id,layer_id,module_id\n")
file(WRITE "${hits}" "${hit_header}")
file(WRITE "${geometry}" "volume_id,layer_id,module_id,cx,cy,cz\n8,2,1,10,0,0\n8,4,1,20,0,0\n")

function(run_cli budget output expected_status expected_message)
    execute_process(COMMAND "${TRACKGRAPH}" "${hits}" "${geometry}" indexed
        0.001 100 0.001 "${budget}" "${output}"
        RESULT_VARIABLE status OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
    if(NOT status STREQUAL expected_status OR NOT "${stdout}${stderr}" MATCHES "${expected_message}")
        message(FATAL_ERROR "CLI exit=${status}, output=${stdout}${stderr}")
    endif()
endfunction()

run_cli("-18446744073709551615" "-" "1" "invalid edge budget")
run_cli("10" "${hits}" "1" "edge output must not overwrite an input file")
file(READ "${hits}" actual_header)
if(NOT actual_header STREQUAL hit_header)
    message(FATAL_ERROR "CLI modified the input fixture")
endif()
run_cli("10" "-" "0" "\"edges\":0")
