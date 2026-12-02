### Fixed

- `jabara compress` takes a safetensors file that holds a tensor of a dtype in the safetensors specification that Jabara has no type for (`F8_E4M3` and the other FP8 types, `F4`, `F6_E2M3`, `F6_E3M2`), keeping its bytes as `uint8` with the role `other`, and restores the file byte for byte; such a file used to be refused as "not a valid safetensors file", and failed the whole directory. A dtype outside the specification is still refused, with a message that says so.
