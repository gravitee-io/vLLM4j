/*
 * Copyright © 2015 The Gravitee team (http://gravitee.io)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.gravitee.vllm.engine;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;

/**
 * KV cache sizing options of {@link VllmEngineBuilder}: the block size, the
 * extensible KV cache vLLM 0.34 turned on by default on CUDA, and a fixed
 * KV cache size.
 *
 * <p>Only what the builder records is tested here. Each value goes to
 * {@code EngineArgs} unchanged, and an unset one is left out so that vLLM
 * applies its own default, which is why they are nullable.
 *
 * @author GraviteeSource Team
 */
class KvCacheOptionsTest {

  @Test
  void leaves_every_kv_cache_option_to_vllm_by_default() {
    var builder = VllmEngine.builder();

    assertThat(builder.blockSize()).isNull();
    assertThat(builder.enableExtensibleKvCache()).isNull();
    assertThat(builder.kvCacheMemoryBytes()).isNull();
  }

  @Test
  void records_the_kv_cache_options_it_is_given() {
    var builder = VllmEngine.builder()
      .blockSize(16)
      .enableExtensibleKvCache(false)
      .kvCacheMemoryBytes(2L * 1024 * 1024 * 1024);

    assertThat(builder.blockSize()).isEqualTo(16);
    assertThat(builder.enableExtensibleKvCache()).isFalse();
    // Past Integer.MAX_VALUE: a KV cache budget is routinely several GiB.
    assertThat(builder.kvCacheMemoryBytes()).isEqualTo(2_147_483_648L);
  }

  @Test
  void rejects_a_block_size_that_is_not_positive() {
    assertThatThrownBy(() -> VllmEngine.builder().blockSize(0))
      .isInstanceOf(IllegalArgumentException.class)
      .hasMessageContaining("blockSize");
  }

  @Test
  void rejects_a_kv_cache_size_that_is_not_positive() {
    assertThatThrownBy(() -> VllmEngine.builder().kvCacheMemoryBytes(-1))
      .isInstanceOf(IllegalArgumentException.class)
      .hasMessageContaining("kvCacheMemoryBytes");
  }
}
